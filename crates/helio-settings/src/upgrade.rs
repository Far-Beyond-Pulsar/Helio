//! Bringing the values a project stored to what the groups describe now
//! ([`upgrade`]): keys that were replaced, values out of range, and values from
//! before the choice they follow existed.

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::host::{HostValues, CUSTOM};
use crate::{upscale, Group, Kind, Setting, Value, RENDERER};

/// The key an older project stores a setting under, and what its value meant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Was {
    pub key: &'static str,
    pub unit: WasUnit,
}

/// The unit of a replaced key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasUnit {
    /// The setting's own.
    Same,
    /// Pixels of the resolution frames render at; the setting is in display
    /// pixels ([`crate::Unit::DisplayPixels`]).
    RenderPixels,
}

/// Values by group and key.
pub type Stored = BTreeMap<(String, String), Value>;

/// One change [`upgrade`] made, for the host's log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Upgrade {
    /// A replaced key was read once and converted.
    Converted(String),
    /// A value was outside what the setting takes.
    Corrected(String),
}

fn at(group: &Group, setting: &Setting) -> (String, String) {
    (group.key.to_string(), setting.key.to_string())
}

/// Brings `stored`, the values a project's files hold for `groups`, up to date,
/// and says what it changed:
///
/// - a replaced key ([`Setting::was`]) becomes the setting's, converted, unless
///   the setting is stored too; the old key is gone;
/// - a value outside the setting's range becomes the nearest one in it, and one
///   the setting cannot hold is dropped;
/// - a value that would be covered by a choice the project does not store (it
///   was written before that choice existed) turns the choice to [`CUSTOM`],
///   so it keeps its effect.
pub fn upgrade(groups: &[&'static Group], stored: &mut Stored) -> Vec<Upgrade> {
    let mut changes = Vec::new();
    // The scale this project's old render pixels were counted at.
    let scale = f64::from(upscale::render_scale(&RENDERER.resolve(|key| {
        stored.get(&(RENDERER.key.to_string(), key.to_string())).cloned()
    })));
    for group in groups {
        for setting in group.settings {
            let Some(was) = setting.was else { continue };
            let Some(old) = stored.remove(&(group.key.to_string(), was.key.to_string())) else {
                continue;
            };
            let place = at(group, setting);
            if stored.contains_key(&place) {
                continue;
            }
            let new = match (was.unit, &old) {
                (WasUnit::RenderPixels, Value::Number(n)) => Value::Number(rounded(n / scale)),
                _ => old.clone(),
            };
            changes.push(Upgrade::Converted(format!(
                "{}.{} {} is now {}.{} {}",
                group.key, was.key, shown(&old), group.key, setting.key, shown(&new)
            )));
            stored.insert(place, new);
        }
    }
    for group in groups {
        for setting in group.settings {
            let place = at(group, setting);
            let Some(value) = stored.get(&place).cloned() else { continue };
            let name = format!("{}.{}", group.key, setting.key);
            match setting.accept(value.clone()) {
                Some(held) => {
                    if outside(setting, &value) {
                        changes.push(Upgrade::Corrected(format!(
                            "{name} is {}, outside {}: using {}",
                            shown(&value), range(setting), shown(&held)
                        )));
                    }
                    stored.insert(place, held);
                }
                None => {
                    changes.push(Upgrade::Corrected(format!(
                        "{name} cannot be {}: using {}",
                        shown(&value), shown(&setting.default)
                    )));
                    stored.remove(&place);
                }
            }
        }
    }
    // Each pass can turn a choice whose own driver then has to turn too.
    while let Some((driver, by)) = covered(groups, stored) {
        changes.push(Upgrade::Converted(format!("{}.{} is now {CUSTOM}, for the stored {by}", driver.0, driver.1)));
        stored.insert(driver, Value::Text(Cow::Borrowed(CUSTOM)));
    }
    changes
}

/// A choice that is not stored and covers a stored value with another one, and
/// that value's name.
fn covered(groups: &[&'static Group], stored: &Stored) -> Option<((String, String), String)> {
    let read = |group: &str, key: &str| stored.get(&(group.to_string(), key.to_string())).cloned();
    let values = HostValues { groups, stored: &read };
    for group in groups {
        for setting in group.settings {
            let (Some(own), Some(given)) = (read(group.key, setting.key), values.given(setting)) else {
                continue;
            };
            let Some(driver) = values.driver(setting) else { continue };
            // A driver that is stored was chosen, by the project or by a pass before this one.
            if own != given && read(driver.0.key, driver.1.key).is_none() {
                return Some((at(driver.0, driver.1), format!("{}.{}", group.key, setting.key)));
            }
        }
    }
    None
}

/// The choices a host must store although they are at their default, given
/// which settings differ from theirs (`changed`): without them [`upgrade`]
/// would take the values they cover for a project's from before they existed.
pub fn pinned(
    groups: &[&'static Group],
    changed: impl Fn(&str, &str) -> bool,
) -> Vec<(&'static str, &'static str)> {
    let values = HostValues { groups, stored: &|_, _| None };
    let mut pinned = Vec::new();
    for group in groups {
        for setting in group.settings.iter().filter(|s| changed(group.key, s.key)) {
            if let Some((group, driver)) = values.driver(setting) {
                if !changed(group.key, driver.key) && !pinned.contains(&(group.key, driver.key)) {
                    pinned.push((group.key, driver.key));
                }
            }
        }
    }
    pinned
}

/// To a hundredth: what a person would have typed.
fn rounded(n: f64) -> f64 {
    (n * 100.0).round() / 100.0
}

fn shown(value: &Value) -> String {
    match value {
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::Text(t) => t.to_string(),
        Value::Color(c) => format!("{c:?}"),
    }
}

/// Whether a number is outside the setting's range (rounding to a whole one is
/// no correction).
fn outside(setting: &Setting, value: &Value) -> bool {
    let (min, max) = match setting.kind {
        Kind::Number { min, max, .. } => (min, max),
        Kind::Integer { min, max } => (min as f64, max as f64),
        _ => return false,
    };
    value.number().is_some_and(|n| !(min..=max).contains(&n))
}

fn range(setting: &Setting) -> String {
    match setting.kind {
        Kind::Number { min, max, .. } => format!("{min} to {max}"),
        Kind::Integer { min, max } => format!("{min} to {max}"),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        advanced, choice, display_pixels, following, live, number, pick, replaces, toggle, Choice, Fixed, Follows,
    };

    const OPTIONS: &[Choice] = &[choice("low", "Low"), choice("medium", "Medium"), choice(CUSTOM, "Custom")];

    /// `overall` leads `detail` (another choice), which leads two numbers, one of another group.
    static FRONT: Group = Group {
        key: "front",
        title: "",
        description: "",
        settings: &[
            live(pick("overall", "", "", OPTIONS, "medium", "")),
            following(
                Follows {
                    group: "front",
                    key: "overall",
                    values: &[("low", Fixed::Text("low")), ("medium", Fixed::Text("medium"))],
                },
                live(pick("detail", "", "", OPTIONS, "medium", "")),
            ),
            following(DETAIL, live(number("near", "", "", (0.0, 10.0, 1.0), 4.0, ""))),
        ],
    };

    const DETAIL: Follows = Follows {
        group: "front",
        key: "detail",
        values: &[("low", Fixed::Number(2.0)), ("medium", Fixed::Number(4.0))],
    };

    static OTHER: Group = Group {
        key: "other",
        title: "",
        description: "",
        settings: &[
            following(
                DETAIL,
                replaces(
                    "size_pixels",
                    WasUnit::RenderPixels,
                    advanced(display_pixels(number("size", "", "", (0.0, 1000.0, 1.0), 4.0, ""))),
                ),
            ),
            number("band", "", "", (0.0, 0.5, 0.05), 0.0, ""),
            toggle("on", "", "", true, ""),
        ],
    };

    static GROUPS: &[&Group] = &[&RENDERER, &FRONT, &OTHER];

    fn stored(values: &[(&str, &str, Value)]) -> Stored {
        values
            .iter()
            .map(|(group, key, value)| ((group.to_string(), key.to_string()), value.clone()))
            .collect()
    }

    fn text(t: &'static str) -> Value {
        Value::Text(Cow::Borrowed(t))
    }

    fn effective(stored: &Stored, group: &str, key: &str) -> Value {
        let read = |group: &str, key: &str| stored.get(&(group.to_string(), key.to_string())).cloned();
        let values = HostValues { groups: GROUPS, stored: &read };
        values.value(values.find(group, key).expect("registered"))
    }

    #[test]
    fn the_test_groups_follow_each_other_without_a_fault() {
        assert_eq!(HostValues { groups: GROUPS, stored: &|_, _| None }.faults(), Vec::<String>::new());
    }

    #[test]
    fn a_choice_gives_what_follows_it_its_value_down_the_chain() {
        let none = Stored::new();
        assert_eq!(effective(&none, "other", "size"), Value::Number(4.0));
        let low = stored(&[("front", "overall", text("low")), ("other", "size", Value::Number(9.0))]);
        assert_eq!(effective(&low, "front", "detail"), text("low"));
        assert_eq!(effective(&low, "other", "size"), Value::Number(2.0), "the stored value waits for Custom");
        let own = stored(&[
            ("front", "overall", text(CUSTOM)),
            ("front", "detail", text(CUSTOM)),
            ("other", "size", Value::Number(9.0)),
        ]);
        assert_eq!(effective(&own, "other", "size"), Value::Number(9.0));
        assert_eq!(effective(&own, "front", "near"), Value::Number(4.0));
    }

    #[test]
    fn a_group_whose_driver_is_not_registered_has_its_own_values() {
        let values = HostValues { groups: &[&OTHER], stored: &|_, key| (key == "size").then_some(Value::Number(7.0)) };
        assert_eq!(values.resolve(&OTHER).number("size"), 7.0);
    }

    /// Changing one value by hand turns the choices above it to Custom and moves nothing else.
    #[test]
    fn customising_a_setting_keeps_every_other_value() {
        let mut values = stored(&[("front", "overall", text("low"))]);
        let before = effective(&values, "front", "near");
        let read = {
            let held = values.clone();
            move |group: &str, key: &str| held.get(&(group.to_string(), key.to_string())).cloned()
        };
        let host = HostValues { groups: GROUPS, stored: &read };
        for (group, setting, value) in host.customise(OTHER.setting("size").unwrap()) {
            values.insert(at(group, setting), value);
        }
        values.insert(("other".into(), "size".into()), Value::Number(3.0));
        assert_eq!(effective(&values, "front", "overall"), text(CUSTOM));
        assert_eq!(effective(&values, "front", "detail"), text(CUSTOM));
        assert_eq!(effective(&values, "front", "near"), before);
        assert_eq!(effective(&values, "other", "size"), Value::Number(3.0));
    }

    /// A size stored in render pixels is converted at the scale the project rendered at, once.
    #[test]
    fn a_size_in_render_pixels_becomes_display_pixels_once() {
        for (rendering, wanted) in [
            (vec![("rendering", "tsr_quality", text("performance"))], 400.0),
            (
                vec![
                    ("rendering", "tsr_quality", text("off")),
                    ("rendering", "render_scale", Value::Number(1.0)),
                ],
                200.0,
            ),
            // Neither stored: "Automatic".
            (vec![], 298.51),
        ] {
            let mut values = stored(&rendering);
            values.insert(("other".into(), "size_pixels".into()), Value::Number(200.0));
            let changes = upgrade(GROUPS, &mut values);
            assert!(!values.contains_key(&("other".to_string(), "size_pixels".to_string())));
            assert_eq!(effective(&values, "other", "size"), Value::Number(wanted), "{changes:?}");
            let settled = values.clone();
            assert!(upgrade(GROUPS, &mut values).is_empty(), "a second time changes nothing");
            assert_eq!(values, settled);
        }
    }

    #[test]
    fn a_value_out_of_range_is_clamped_and_said_once() {
        let mut values = stored(&[("other", "band", Value::Number(2.0)), ("other", "on", text("maybe"))]);
        let changes = upgrade(GROUPS, &mut values);
        assert_eq!(effective(&values, "other", "band"), Value::Number(0.5));
        assert_eq!(effective(&values, "other", "on"), Value::Bool(true));
        assert_eq!(changes.len(), 2, "{changes:?}");
        assert!(changes.contains(&Upgrade::Corrected("other.band is 2, outside 0 to 0.5: using 0.5".into())));
        assert!(upgrade(GROUPS, &mut values).is_empty());
    }

    /// A project's own value from before the choices existed keeps its effect; one that is what the choice
    /// gives anyway turns nothing.
    #[test]
    fn stored_values_from_before_their_choice_turn_it_to_custom() {
        let mut values = stored(&[("other", "size", Value::Number(9.0))]);
        upgrade(GROUPS, &mut values);
        assert_eq!(effective(&values, "other", "size"), Value::Number(9.0));
        assert_eq!(effective(&values, "front", "overall"), text(CUSTOM));
        let mut same = stored(&[("other", "size", Value::Number(4.0))]);
        assert!(upgrade(GROUPS, &mut same).is_empty());
        assert_eq!(effective(&same, "front", "overall"), text("medium"));
    }

    /// Put back to its default with values under it still stored, a choice is stored too, and reads back so.
    #[test]
    fn a_choice_at_its_default_over_stored_values_stays_there() {
        let changed = |group: &str, key: &str| (group, key) == ("other", "size");
        assert_eq!(pinned(GROUPS, changed), [("front", "detail")]);
        let mut values = stored(&[("other", "size", Value::Number(9.0)), ("front", "detail", text("medium"))]);
        assert!(upgrade(GROUPS, &mut values).is_empty());
        assert_eq!(effective(&values, "other", "size"), Value::Number(4.0));
        assert!(pinned(GROUPS, |_, _| false).is_empty());
    }

    #[test]
    fn a_live_choice_takes_a_moment_while_something_under_it_rebuilds() {
        let host = HostValues { groups: GROUPS, stored: &|_, _| None };
        assert!(host.takes_a_moment(host.find("front", "overall").unwrap()));
        assert!(!host.takes_a_moment(host.find("front", "near").unwrap()));
    }
}
