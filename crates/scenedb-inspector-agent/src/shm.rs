//! A named block of memory that two processes map: the ring's backing.
//!
//! Windows: a named mapping backed by the page file. Elsewhere: a POSIX
//! shared memory object. Neither is a file, and both go away with their last
//! user, except that a POSIX object outlives a creator that is killed.

use std::io;

/// A mapped, readable and writable named segment. The mapping lasts as long as
/// this value; the name lasts as long as its creator's.
pub struct SharedMemory(os::Mapping);

impl SharedMemory {
    /// Creates the zero-filled segment `name`. Fails if the name is taken.
    pub fn create(name: &str, size: usize) -> io::Result<Self> {
        os::Mapping::create(name, size).map(Self)
    }

    /// Maps the whole of the segment `name` another user created.
    pub fn open(name: &str) -> io::Result<Self> {
        os::Mapping::open(name).map(Self)
    }

    /// The segment's first byte, aligned to a page.
    pub fn as_ptr(&self) -> *mut u8 {
        self.0.as_ptr()
    }
}

#[cfg(windows)]
mod os {
    use std::io;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

    use windows::core::HSTRING;
    use windows::Win32::Foundation::{
        GetLastError, ERROR_ALREADY_EXISTS, HANDLE, INVALID_HANDLE_VALUE,
    };
    use windows::Win32::System::Memory::{
        CreateFileMappingW, MapViewOfFile, OpenFileMappingW, UnmapViewOfFile, FILE_MAP_ALL_ACCESS,
        MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE,
    };

    pub struct Mapping {
        view: MEMORY_MAPPED_VIEW_ADDRESS,
        /// Windows forgets the name when the last handle closes, mapped or not.
        _handle: OwnedHandle,
    }

    // SAFETY: the view is plain memory, valid from any thread until `drop`.
    unsafe impl Send for Mapping {}
    unsafe impl Sync for Mapping {}

    impl Mapping {
        pub fn create(name: &str, size: usize) -> io::Result<Self> {
            let size = size as u64;
            // SAFETY: the name outlives the call, and the handle is ours to close.
            let (handle, existed) = unsafe {
                let handle = CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    None,
                    PAGE_READWRITE,
                    (size >> 32) as u32,
                    size as u32,
                    &HSTRING::from(name),
                )?;
                // A taken name is a success that returns the other mapping.
                let existed = GetLastError() == ERROR_ALREADY_EXISTS;
                (OwnedHandle::from_raw_handle(handle.0), existed)
            };
            if existed {
                return Err(io::ErrorKind::AlreadyExists.into());
            }
            Self::map(handle)
        }

        pub fn open(name: &str) -> io::Result<Self> {
            // SAFETY: the name outlives the call, and the handle is ours to close.
            let handle = unsafe {
                let handle = OpenFileMappingW(FILE_MAP_ALL_ACCESS.0, false, &HSTRING::from(name))?;
                OwnedHandle::from_raw_handle(handle.0)
            };
            Self::map(handle)
        }

        fn map(handle: OwnedHandle) -> io::Result<Self> {
            // SAFETY: `handle` is an open mapping; a length of 0 maps all of it.
            let view = unsafe {
                MapViewOfFile(HANDLE(handle.as_raw_handle()), FILE_MAP_ALL_ACCESS, 0, 0, 0)
            };
            if view.Value.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                view,
                _handle: handle,
            })
        }

        pub fn as_ptr(&self) -> *mut u8 {
            self.view.Value.cast()
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            // SAFETY: `map` mapped this view and nothing else unmaps it.
            let _ = unsafe { UnmapViewOfFile(self.view) };
        }
    }
}

#[cfg(unix)]
mod os {
    use std::ffi::CString;
    use std::fs::File;
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd};

    pub struct Mapping {
        base: *mut u8,
        len: usize,
        /// Set by the creator, which removes the name when it is done.
        _name: Option<UnlinkOnDrop>,
    }

    // SAFETY: the mapping is plain memory, valid from any thread until `drop`.
    unsafe impl Send for Mapping {}
    unsafe impl Sync for Mapping {}

    struct UnlinkOnDrop(CString);

    impl Drop for UnlinkOnDrop {
        fn drop(&mut self) {
            // SAFETY: a valid C string.
            unsafe { libc::shm_unlink(self.0.as_ptr()) };
        }
    }

    impl Mapping {
        pub fn create(name: &str, size: usize) -> io::Result<Self> {
            let name = CString::new(name)?;
            let object = shm_open(&name, libc::O_CREAT | libc::O_EXCL | libc::O_RDWR)?;
            let name = UnlinkOnDrop(name);
            object.set_len(size as u64)?;
            Self::map(&object, size, Some(name))
        }

        pub fn open(name: &str) -> io::Result<Self> {
            let object = shm_open(&CString::new(name)?, libc::O_RDWR)?;
            let size = object.metadata()?.len() as usize;
            Self::map(&object, size, None)
        }

        fn map(object: &File, len: usize, name: Option<UnlinkOnDrop>) -> io::Result<Self> {
            // SAFETY: a new mapping at an address the system picks. It keeps the
            // object alive after `object` closes.
            let base = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    object.as_raw_fd(),
                    0,
                )
            };
            if base == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                base: base.cast(),
                len,
                _name: name,
            })
        }

        pub fn as_ptr(&self) -> *mut u8 {
            self.base
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            // SAFETY: `map` mapped exactly this range and nothing else unmaps it.
            unsafe { libc::munmap(self.base.cast(), self.len) };
        }
    }

    fn shm_open(name: &CString, flags: libc::c_int) -> io::Result<File> {
        let owner_only: libc::c_uint = 0o600;
        // SAFETY: a valid C string; the descriptor returned is ours to close.
        unsafe {
            let fd = libc::shm_open(name.as_ptr(), flags, owner_only);
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(File::from_raw_fd(fd))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SharedMemory;
    use crate::ring::{region_size, RingView};

    fn name(test: &str) -> String {
        format!("scenedb-shm-{test}-{}", std::process::id())
    }

    #[test]
    fn a_reader_sees_what_the_creator_publishes() {
        let name = name("ring");
        let writer = SharedMemory::create(&name, region_size(3, 4096)).unwrap();
        let ring = unsafe { RingView::init(writer.as_ptr(), 3, 4096) };
        let reader = SharedMemory::open(&name).unwrap();
        let view = unsafe { RingView::attach(reader.as_ptr()) }.unwrap();

        // The last slot's last byte: all of the segment is mapped on both sides.
        let payload: Vec<u8> = (0..4096).map(|i| i as u8).collect();
        assert!(ring.publish(2, &payload));
        assert_eq!(view.read_latest(1).unwrap(), payload);
        assert!(view.publish_request(0, b"request"));
        assert_eq!(ring.read_request(1).unwrap(), b"request");
    }

    #[test]
    fn a_taken_name_is_refused_and_left_alone() {
        let name = name("taken");
        let first = SharedMemory::create(&name, 4096).unwrap();
        unsafe { first.as_ptr().write(7) };
        let error = SharedMemory::create(&name, 4096).err().unwrap();
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        let still = SharedMemory::open(&name).unwrap();
        assert_eq!(unsafe { still.as_ptr().read() }, 7);
    }

    #[test]
    fn the_name_is_free_once_the_creator_is_gone() {
        let name = name("gone");
        assert!(SharedMemory::open(&name).is_err());
        drop(SharedMemory::create(&name, 4096).unwrap());
        assert!(SharedMemory::open(&name).is_err());
        SharedMemory::create(&name, 4096).unwrap();
    }
}
