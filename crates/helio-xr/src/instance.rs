//! OpenXR instance / system negotiation.

use openxr::sys::Handle as _;

use crate::{Result, XrError};

/// OpenXR debug-utils messenger callback.
///
/// Forwards runtime messages into the `log` crate. Severity is mapped onto the
/// log level; message *type* is reported as a raw mask (the openxr-sys bitmask
/// types do not implement `Debug`).
unsafe extern "system" fn debug_utils_callback(
    severity: openxr::sys::DebugUtilsMessageSeverityFlagsEXT,
    ty: openxr::sys::DebugUtilsMessageTypeFlagsEXT,
    data: *const openxr::sys::DebugUtilsMessengerCallbackDataEXT,
    _user_data: *mut std::ffi::c_void,
) -> openxr::sys::Bool32 {
    if !data.is_null() {
        let message = unsafe { (*data).message };
        if !message.is_null() {
            let msg = unsafe { std::ffi::CStr::from_ptr(message) }.to_string_lossy();
            let ty_mask = ty.into_raw();
            let msg = format!("[OpenXR 0x{ty_mask:x}] {msg}");
            if severity.contains(openxr::sys::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
                log::error!("{msg}");
            } else if severity.contains(openxr::sys::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
                log::warn!("{msg}");
            } else {
                log::debug!("{msg}");
            }
        }
    }
    openxr::sys::FALSE
}

/// A connected OpenXR instance and the system it drives.
///
/// Owns the raw `openxr::Instance`; when dropped, any debug-utils messenger is
/// destroyed *before* the instance goes away.
pub struct XrInstance {
    pub instance: openxr::Instance,
    pub system: openxr::SystemId,
    /// Vulkan version range required by the runtime for this system.
    pub requirements: openxr::vulkan::Requirements,
    debug_messenger: Option<openxr::sys::DebugUtilsMessengerEXT>,
}

impl XrInstance {
    /// Connect to the OpenXR runtime, create an instance with the Vulkan
    /// graphics binding enabled, and pick the HMD system.
    ///
    /// The loader is loaded dynamically (`openxr_loader` on the dynamic
    /// loader search path).
    pub fn create(application_name: &str) -> Result<Self> {
        // An Android loader has to be told the process's Java VM and activity
        // before anything else is asked of it. Both come from `ndk_context`,
        // which the application has pointed at its activity by now.
        #[cfg(target_os = "android")]
        let platform = {
            let context = ndk_context::android_context();
            // SAFETY: the application's own VM and activity, which outlive the instance.
            unsafe { openxr::AndroidPlatformInfo::new(context.vm(), context.context()) }
        };
        #[cfg(not(target_os = "android"))]
        let platform = ();
        let entry = load_entry(&platform)?;

        let supported = entry.enumerate_extensions()?;

        // Enable the Vulkan graphics binding (prefer XR_KHR_vulkan_enable2,
        // fall back to the legacy XR_KHR_vulkan_enable) plus debug utils if
        // the runtime offers them.
        // An empty ExtensionSet asks for nothing; never request an extension
        // the runtime does not advertise (create_instance would fail). The
        // struct is `#[non_exhaustive]`, so it is mutated rather than built
        // with a struct literal.
        let mut extensions = openxr::ExtensionSet::default();
        extensions.khr_vulkan_enable2 = supported.khr_vulkan_enable2;
        extensions.khr_vulkan_enable = !supported.khr_vulkan_enable2 && supported.khr_vulkan_enable;
        extensions.ext_debug_utils = supported.ext_debug_utils;
        // Optional runtime query for the active HMD display cadence. Keep it
        // optional so SteamVR runtimes without the FB extension still work.
        extensions.fb_display_refresh_rate = supported.fb_display_refresh_rate;
        // Android's runtimes take the VM and activity when the instance is
        // created, and refuse one made without them.
        #[cfg(target_os = "android")]
        {
            extensions.khr_android_create_instance = supported.khr_android_create_instance;
        }
        // To put the runtime's times beside the host's (a profiler's).
        #[cfg(windows)]
        {
            extensions.khr_win32_convert_performance_counter_time =
                supported.khr_win32_convert_performance_counter_time;
        }

        // ── API version negotiation ──────────────────────────────────────────
        //
        // `xrCreateInstance` fails outright if the runtime does not implement the
        // requested API version, and the loader reports that as the singularly unhelpful
        // "LoaderInstance::CreateInstance chained CreateInstance call failed" — no mention
        // of versions at all.
        //
        // Requesting `CURRENT_API_VERSION` unconditionally is therefore a compatibility
        // trap: the openxr crate tracks the newest published spec (1.1.54 as of 0.21), and
        // SteamVR — probably the most common desktop runtime — still implements only 1.0.
        // Against SteamVR that request fails 100% of the time, and the app silently falls
        // back to flat rendering.
        //
        // So: ask for the newest, and fall back to 1.0 if the runtime refuses. Nothing
        // here uses a 1.1-only feature, so 1.0 is a complete fallback rather than a
        // degraded mode.
        const OPENXR_1_0: openxr::Version = openxr::Version::new(1, 0, 34);

        let app_info = |api_version| openxr::ApplicationInfo {
            application_name,
            application_version: 0,
            engine_name: "Helio",
            engine_version: 0,
            api_version,
        };

        let create = |api_version| {
            entry.create_instance(&app_info(api_version), &extensions, &[], &platform)
        };
        let instance = match create(openxr::CURRENT_API_VERSION) {
            Ok(instance) => instance,
            Err(newest_error) => {
                log::info!(
                    "OpenXR runtime rejected API {} ({newest_error}); retrying at {}",
                    openxr::CURRENT_API_VERSION,
                    OPENXR_1_0,
                );
                create(OPENXR_1_0)?
            }
        };

        let system = instance
            .system(openxr::FormFactor::HEAD_MOUNTED_DISPLAY)
            .map_err(|e| XrError::Platform(format!("no HMD system available ({e})")))?;

        let requirements = instance.graphics_requirements::<openxr::vulkan::Vulkan>(system)?;

        let debug_messenger = Self::create_debug_messenger(&instance)?;

        if let Ok(props) = instance.properties() {
            log::info!(
                "OpenXR runtime '{}' v{} (system {}, Vulkan {}.{})",
                props.runtime_name,
                props.runtime_version,
                system.into_raw(),
                requirements.min_api_version_supported.major(),
                requirements.min_api_version_supported.minor(),
            );
        }

        Ok(Self {
            instance,
            system,
            requirements,
            debug_messenger,
        })
    }

    /// `time` as a `QueryPerformanceCounter` reading, where the runtime
    /// converts it (`XR_KHR_win32_convert_performance_counter_time`).
    #[cfg(windows)]
    pub fn performance_counter(&self, time: openxr::Time) -> Option<i64> {
        let extension = self
            .instance
            .exts()
            .khr_win32_convert_performance_counter_time
            .as_ref()?;
        let mut counter = 0_i64;
        // SAFETY: the extension was enabled on this live instance, and
        // `counter` is the LARGE_INTEGER it writes.
        let result = unsafe {
            (extension.convert_time_to_win32_performance_counter)(
                self.instance.as_raw(),
                time,
                &mut counter,
            )
        };
        (result.into_raw() >= 0).then_some(counter)
    }

    /// Whether the debug-utils messenger is active.
    pub fn debug_utils_enabled(&self) -> bool {
        self.debug_messenger.is_some()
    }

    fn create_debug_messenger(
        instance: &openxr::Instance,
    ) -> Result<Option<openxr::sys::DebugUtilsMessengerEXT>> {
        let Some(ext) = instance.exts().ext_debug_utils.as_ref() else {
            return Ok(None);
        };
        let create_info = openxr::sys::DebugUtilsMessengerCreateInfoEXT {
            ty: openxr::sys::DebugUtilsMessengerCreateInfoEXT::TYPE,
            next: std::ptr::null(),
            message_severities: openxr::sys::DebugUtilsMessageSeverityFlagsEXT::VERBOSE
                | openxr::sys::DebugUtilsMessageSeverityFlagsEXT::INFO
                | openxr::sys::DebugUtilsMessageSeverityFlagsEXT::WARNING
                | openxr::sys::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            message_types: openxr::sys::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | openxr::sys::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | openxr::sys::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE
                | openxr::sys::DebugUtilsMessageTypeFlagsEXT::CONFORMANCE,
            user_callback: Some(debug_utils_callback),
            user_data: std::ptr::null_mut(),
        };
        let mut out = openxr::sys::DebugUtilsMessengerEXT::NULL;
        let result = unsafe {
            (ext.create_debug_utils_messenger)(instance.as_raw(), &create_info, &mut out)
        };
        if result.into_raw() < 0 {
            // Debug utils are best-effort; do not fail instance creation over
            // them.
            log::warn!("failed to create OpenXR debug utils messenger: {result}");
            return Ok(None);
        }
        log::debug!("OpenXR debug utils messenger active");
        Ok(Some(out))
    }
}

impl Drop for XrInstance {
    fn drop(&mut self) {
        // Destroy the messenger before `self.instance` (and with it the raw
        // XrInstance) is dropped.
        let messenger = self.debug_messenger.take();
        if let Some(messenger) = messenger {
            if let Some(ext) = self.instance.exts().ext_debug_utils.as_ref() {
                let destroy = ext.destroy_debug_utils_messenger;
                unsafe { (destroy)(messenger) };
            }
        }
    }
}

/// Load the OpenXR loader.
///
/// Tries the standard dynamic loader first (`openxr_loader.dll` on the system
/// search path), then falls back to the `openxr_loader.dll` shipped by common
/// SteamVR installs. A descriptive error is produced when no loader can be
/// found, with hints about `XR_RUNTIME_JSON` / installing a runtime.
/// Load the OpenXR loader an Android application ships among its native
/// libraries (`libopenxr_loader.so`, from Khronos's Android loader package).
#[cfg(target_os = "android")]
fn load_entry(platform: &openxr::AndroidPlatformInfo) -> Result<openxr::Entry> {
    // SAFETY: the loader is a library of the application's own package.
    unsafe { openxr::Entry::load(platform) }.map_err(|error| {
        XrError::Load(format!(
            "libopenxr_loader.so could not be loaded from the application ({error}). The \
             app's native libraries must include Khronos's Android OpenXR loader."
        ))
    })
}

#[cfg(not(target_os = "android"))]
// Looks for this machine's OpenXR loader (std-fs-allowed.txt).
#[allow(clippy::disallowed_methods)]
fn load_entry(platform: &()) -> Result<openxr::Entry> {
    use std::path::PathBuf;

    let mut attempts: Vec<String> = Vec::new();

    match unsafe { openxr::Entry::load(platform) } {
        Ok(entry) => return Ok(entry),
        Err(e) => attempts.push(format!("system search path ({e})")),
    }

    // Common SteamVR `openxr_loader.dll` locations. Recent SteamVR ships it in
    // `bin\win64`; older versions used `openxr\win64`.
    const STEAMVR_LOADER_BIN: &str = "steamapps\\common\\SteamVR\\bin\\win64\\openxr_loader.dll";
    const STEAMVR_LOADER_OPENXR: &str =
        "steamapps\\common\\SteamVR\\openxr\\win64\\openxr_loader.dll";
    let mut candidates = Vec::new();
    for base in [
        "C:\\Program Files (x86)\\Steam",
        "C:\\Program Files\\Steam",
        "D:\\Program Files (x86)\\Steam",
        "D:\\Program Files\\Steam",
    ] {
        candidates.push(PathBuf::from(base).join(STEAMVR_LOADER_BIN));
        candidates.push(PathBuf::from(base).join(STEAMVR_LOADER_OPENXR));
    }
    // Respect a non-standard Steam library via the registry when available.
    if let Ok(steam) = std::env::var("STEAM_INSTALL") {
        let steam = PathBuf::from(steam);
        candidates.push(steam.join(STEAMVR_LOADER_BIN));
        candidates.push(steam.join(STEAMVR_LOADER_OPENXR));
    }
    // Meta / Oculus runtime directories sometimes bundle the loader.
    for dir in [
        "C:\\Program Files\\Meta Horizon\\Support\\oculus-runtime",
        "C:\\Program Files\\Oculus\\Support\\oculus-runtime",
        "C:\\Program Files\\Meta Horizon\\Support\\openxr",
    ] {
        candidates.push(PathBuf::from(dir).join("openxr_loader.dll"));
    }

    for path in candidates {
        if path.exists() {
            match unsafe { openxr::Entry::load_from(&path, platform) } {
                Ok(entry) => {
                    log::info!("[XR] loaded OpenXR loader from {}", path.display());
                    return Ok(entry);
                }
                Err(e) => attempts.push(format!("{} ({e})", path.display())),
            }
        }
    }

    Err(XrError::Load(format!(
        "could not find the OpenXR loader (openxr_loader.dll). Tried: {}.\n\
         This machine has an OpenXR runtime registered (HKEY_LOCAL_MACHINE\\SOFTWARE\\\
         Khronos\\OpenXR\\1\\ActiveRuntime) but the Khronos reference loader is not \
         installed anywhere on the system search path.\n\
         Hints:\n\
         \x20  - Install the loader: download openxr_loader.dll from the Khronos \
         OpenXR-SDK releases (https://github.com/KhronosGroup/OpenXR-SDK/releases) and \
         place it next to this executable or on PATH, then re-run.\n\
         \x20  - Installing SteamVR also provides the loader.\n\
         \x20  - Alternatively set XR_RUNTIME_JSON to your runtime's manifest and ensure \
         openxr_loader.dll is on PATH.",
        attempts.join("; ")
    )))
}
