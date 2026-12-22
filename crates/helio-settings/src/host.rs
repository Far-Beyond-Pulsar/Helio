//! A host's stored values over every group it registered ([`HostValues`]):
//! what each setting is worth once the choices it follows are read.

use std::borrow::Cow;

use crate::{Applies, Group, Kind, Resolved, Setting, Value};

/// The option of a driving choice ([`Follows`]) under which the settings that
/// follow it hold their own values.
pub const CUSTOM: &str = "custom";

/// A value a choice gives to a setting that follows it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fixed {
    Bool(bool),
    Number(f64),
    Text(&'static str),
}

impl From<Fixed> for Value {
    fn from(fixed: Fixed) -> Self {
        match fixed {
            Fixed::Bool(b) => Value::Bool(b),
            Fixed::Number(n) => Value::Number(n),
            Fixed::Text(t) => Value::Text(Cow::Borrowed(t)),
        }
    }
}

/// A setting that follows a choice, its driver: for each option of the driver
/// listed here it has that option's value, whatever is stored for it. Under an
/// option not listed ([`CUSTOM`]), or while no registered group holds the
/// driver, it has its own. A driver can follow another one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Follows {
    /// The driver's group and key.
    pub group: &'static str,
    pub key: &'static str,
    pub values: &'static [(&'static str, Fixed)],
}

impl Follows {
    /// What the driver's option `choice` gives.
    pub fn value(&self, choice: &str) -> Option<Value> {
        self.values
            .iter()
            .find(|(option, _)| *option == choice)
            .map(|(_, fixed)| (*fixed).into())
    }
}

/// A place in the settings: a group and one of its settings.
pub type Place = (&'static Group, &'static Setting);

/// The groups a host registered and the values it stores for them.
pub struct HostValues<'a> {
    pub groups: &'a [&'static Group],
    /// The stored value of a group's key (`None`: not stored).
    pub stored: &'a dyn Fn(&str, &str) -> Option<Value>,
}

impl HostValues<'_> {
    /// The registered setting `group.key`.
    pub fn find(&self, group: &str, key: &str) -> Option<Place> {
        let group = *self.groups.iter().find(|g| g.key == group)?;
        Some((group, group.setting(key)?))
    }

    /// The choice `setting` follows, while its group is registered.
    pub fn driver(&self, setting: &Setting) -> Option<Place> {
        let follows = setting.follows?;
        self.find(follows.group, follows.key)
    }

    /// The settings that follow `driver`.
    pub fn followers(&self, driver: Place) -> Vec<Place> {
        self.groups
            .iter()
            .flat_map(|group| group.settings.iter().map(move |setting| (*group, setting)))
            .filter(|(_, setting)| {
                setting
                    .follows
                    .is_some_and(|f| f.group == driver.0.key && f.key == driver.1.key)
            })
            .collect()
    }

    /// What the choice `setting` follows gives it now (`None`: it has its own
    /// value).
    pub fn given(&self, setting: &Setting) -> Option<Value> {
        let driver = self.driver(setting)?;
        let choice = self.value(driver);
        setting.accept(setting.follows?.value(choice.text()?)?)
    }

    /// The setting's value in effect.
    pub fn value(&self, (group, setting): Place) -> Value {
        self.given(setting)
            .or_else(|| (self.stored)(group.key, setting.key).and_then(|v| setting.accept(v)))
            .unwrap_or_else(|| setting.default.clone())
    }

    /// `group`'s values in effect.
    pub fn resolve(&self, group: &'static Group) -> Resolved {
        let values = group.settings.iter().map(|s| self.value((group, s))).collect();
        Resolved::new(group, values)
    }

    /// What must be stored for `setting` to have a value of its own: its driver
    /// (and that one's, up the chain) turns to [`CUSTOM`], and every other
    /// setting that followed it keeps the value it has now. In the order to
    /// store them; empty where the setting has its own value already.
    pub fn customise(&self, setting: &Setting) -> Vec<(&'static Group, &'static Setting, Value)> {
        if self.given(setting).is_none() {
            return Vec::new();
        }
        let Some(driver) = self.driver(setting) else {
            return Vec::new();
        };
        let mut writes = self.customise(driver.1);
        writes.extend(
            self.followers(driver)
                .into_iter()
                .map(|place| (place.0, place.1, self.value(place))),
        );
        writes.push((driver.0, driver.1, Value::Text(Cow::Borrowed(CUSTOM))));
        writes
    }

    /// Whether changing the setting can rebuild the renderer: it does itself,
    /// or a setting that follows it does.
    pub fn takes_a_moment(&self, place: Place) -> bool {
        place.1.applies.takes_a_moment()
            || self.followers(place).into_iter().any(|f| self.takes_a_moment(f))
    }

    /// What is wrong with how the groups' settings follow each other: a driver
    /// that is not a choice with [`CUSTOM`], an option no value is given for,
    /// a value the setting cannot hold, or a default that is not what the
    /// driver's default gives. For a host's test over the groups it registers.
    pub fn faults(&self) -> Vec<String> {
        let mut faults = Vec::new();
        for group in self.groups {
            for setting in group.settings {
                let name = format!("{}.{}", group.key, setting.key);
                let Some(follows) = setting.follows else {
                    continue;
                };
                let Some((_, driver)) = self.driver(setting) else {
                    faults.push(format!("{name} follows {}.{}, which is not registered", follows.group, follows.key));
                    continue;
                };
                let Kind::Choice(options) = driver.kind else {
                    faults.push(format!("{name} follows {}, which is no choice", driver.key));
                    continue;
                };
                if !options.iter().any(|o| o.value == CUSTOM) {
                    faults.push(format!("{name} follows {}, which has no `{CUSTOM}`", driver.key));
                }
                for option in options.iter().filter(|o| o.value != CUSTOM) {
                    match follows.value(option.value) {
                        None => faults.push(format!("{name}: no value for {} = {}", driver.key, option.value)),
                        Some(v) if setting.accept(v.clone()).as_ref() != Some(&v) => {
                            faults.push(format!("{name}: cannot hold {v:?}"));
                        }
                        Some(v) if driver.default.text() == Some(option.value) && v != setting.default => {
                            faults.push(format!("{name}: its default is not what {} gives by default", driver.key));
                        }
                        Some(_) => {}
                    }
                }
            }
        }
        faults
    }
}

impl Applies {
    /// Whether a change shows only after the renderer rebuilt, which takes
    /// seconds.
    pub fn takes_a_moment(self) -> bool {
        matches!(self, Applies::Rebuild | Applies::LiveThenRebuild)
    }
}
