//! Per-feature settings: each feature defines its own settings type, and a
//! renderer config carries them without knowing any of them.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::Arc;

type Shared = Arc<dyn Any + Send + Sync>;

/// One setting's value, and how it is made for a frame where sizes in it are in
/// display pixels ([`FeatureSettings::insert_scaled`]).
#[derive(Clone)]
struct Entry {
    value: Shared,
    scaled: Option<Arc<dyn Fn(f32) -> Shared + Send + Sync>>,
}

impl Entry {
    fn fixed(value: Shared) -> Self {
        Self {
            value,
            scaled: None,
        }
    }
}

/// Settings of the features a renderer runs, one value per type.
///
/// A feature defines `FooSettings: Clone + Default` and reads it with
/// [`Self::get_or_default`] (or, in a node build,
/// `BuildEnv::setting::<FooSettings>()`); a host edits it with
/// [`Self::edit`]. Cheap to clone: values are shared until edited.
#[derive(Clone, Default)]
pub struct FeatureSettings(HashMap<TypeId, Entry>);

impl FeatureSettings {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the value of type `T`.
    pub fn insert<T: Any + Send + Sync>(&mut self, value: T) {
        self.0
            .insert(TypeId::of::<T>(), Entry::fixed(Arc::new(value)));
    }

    /// Sets the value of type `T` whose sizes on screen a person gives in
    /// display pixels: `at` makes it for the share of the display's resolution
    /// frames render at (1: all of it), with those sizes in render pixels. A
    /// graph's build calls it once, for its frame, so every node of a graph
    /// reads the same sizes and none converts any; outside a build
    /// ([`Self::get`]) the value is the one at scale 1.
    pub fn insert_scaled<T: Any + Send + Sync>(
        &mut self,
        at: impl Fn(f32) -> T + Send + Sync + 'static,
    ) {
        let entry = Entry {
            value: Arc::new(at(1.0)),
            scaled: Some(Arc::new(move |scale| Arc::new(at(scale)) as Shared)),
        };
        self.0.insert(TypeId::of::<T>(), entry);
    }

    /// [`Self::insert`], by value.
    pub fn with<T: Any + Send + Sync>(mut self, value: T) -> Self {
        self.insert(value);
        self
    }

    pub fn get<T: Any>(&self) -> Option<&T> {
        self.0
            .get(&TypeId::of::<T>())
            .and_then(|entry| entry.value.downcast_ref::<T>())
    }

    /// The value of type `T`, or its default when none was set.
    pub fn get_or_default<T: Any + Clone + Default>(&self) -> T {
        self.get::<T>().cloned().unwrap_or_default()
    }

    /// The value of type `T` to edit in place, starting from its default. An
    /// edited value is the same at every scale.
    pub fn edit<T: Any + Send + Sync + Clone + Default>(&mut self) -> &mut T {
        let held = self
            .0
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Entry::fixed(Arc::new(T::default())));
        held.scaled = None;
        let entry = &mut held.value;
        if Arc::get_mut(entry).is_none() {
            let value: T = entry
                .downcast_ref::<T>()
                .expect("settings are stored under their own type id")
                .clone();
            *entry = Arc::new(value);
        }
        Arc::get_mut(entry)
            .and_then(|value| value.downcast_mut::<T>())
            .expect("a freshly made Arc is unique")
    }

    /// The values for a frame rendered at `scale` of the display's resolution.
    pub(crate) fn at_scale(&self, scale: f32) -> impl Iterator<Item = (TypeId, Shared)> + '_ {
        self.0.iter().map(move |(id, entry)| {
            let value = entry
                .scaled
                .as_ref()
                .map_or_else(|| Arc::clone(&entry.value), |at| at(scale));
            (*id, value)
        })
    }
}

impl std::fmt::Debug for FeatureSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FeatureSettings({} values)", self.0.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Default, Debug, PartialEq)]
    struct Foo {
        n: u32,
    }

    #[test]
    fn edit_starts_from_the_default_and_copies_on_write() {
        let mut a = FeatureSettings::new();
        assert_eq!(a.get_or_default::<Foo>(), Foo { n: 0 });
        a.edit::<Foo>().n = 3;
        let b = a.clone();
        a.edit::<Foo>().n = 4;
        assert_eq!(a.get::<Foo>(), Some(&Foo { n: 4 }));
        assert_eq!(b.get::<Foo>(), Some(&Foo { n: 3 }));
    }

    #[test]
    fn a_scaled_value_is_made_for_the_frame() {
        let mut a = FeatureSettings::new().with(7u8);
        a.insert_scaled(|scale| Foo {
            n: (100.0 * scale) as u32,
        });
        let at = |settings: &FeatureSettings, scale| {
            let values: HashMap<_, _> = settings.at_scale(scale).collect();
            assert_eq!(values[&TypeId::of::<u8>()].downcast_ref(), Some(&7u8));
            values[&TypeId::of::<Foo>()]
                .downcast_ref::<Foo>()
                .cloned()
                .unwrap()
        };
        assert_eq!(a.get::<Foo>(), Some(&Foo { n: 100 }));
        assert_eq!(at(&a, 0.5), Foo { n: 50 });
        a.edit::<Foo>().n = 3;
        assert_eq!(at(&a, 0.5), Foo { n: 3 });
    }
}
