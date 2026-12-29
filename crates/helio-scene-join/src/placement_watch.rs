//! [`PlacementWatch`]: whether anything a join places by has changed.
//!
//! Every object's transform is a row of one column, and so are its
//! visibility and its components' owner links, so a column's generation
//! moves whenever any object does, spawns or hides. A join that places a few
//! lights or a fog volume would then place all its rows again, and move the
//! generation of what it publishes, for a crate falling at the other end of
//! the level; every pass that keeps its work while that generation stands
//! (the light tree, the shadow pages, a froxel grid) would redo it too.
//!
//! The watch knows which objects the join's instances sit on, and what those
//! are parented to, from the authored columns' CPU side
//! ([`helio_core::AuthoredColumns`]), and gives the columns generations that
//! move only when a row the join reads is written. It follows the columns'
//! flush records, so a frame costs what was written in it: an instance that
//! came or went, an owner or parent link that changed, and the shorter of
//! the moved objects and the watched ones. A join with no instance watches
//! nothing.
//!
//! It never misses a change: a flush record it cannot follow (another view's
//! frame flushed in between) counts as one.

use crate::{BufferHandle, BufferKey, SceneBufferProjection};
use helio_core::AuthoredColumns;
use std::collections::HashMap;
use std::sync::Arc;

/// Every object's parent (`u32`: its entity index plus one, 0 for none),
/// keyed by the child: the rows SceneDB publishes, the hierarchy resolve
/// composes by and the watch follows. The one place the key is spelled.
pub const OBJECT_PARENTS_KEY: BufferKey = BufferKey::of("object_parent");

/// Every rigid frame's slot (`u32`, 0 for an object that is none), keyed by
/// the object: with the parents, what gives an object its space. The one
/// place the key is spelled.
pub const OBJECT_FRAMES_KEY: BufferKey = BufferKey::of("object_frame");

/// The columns every join places its instances by.
#[derive(Clone, Copy, Debug)]
pub struct PlacementKeys {
    /// Each instance's owner link, keyed by the instance.
    pub owners: BufferKey,
    /// Each object's hidden flag.
    pub hidden: BufferKey,
    /// Each object's transform.
    pub transforms: BufferKey,
}

/// No owner: a detached or disabled instance, which is not placed.
const NOTHING: u32 = u32::MAX;

/// What changed in a column since the watch last looked.
enum Changes {
    None,
    Rows(Arc<[u32]>),
    /// Not known: the first look, or a flush the watch did not see.
    Unknown,
}

/// The last flush of a column the watch has followed.
#[derive(Default)]
struct Followed(Option<u64>);

impl Followed {
    fn changes(&mut self, columns: &AuthoredColumns, key: BufferKey) -> Changes {
        // A column with no flush yet holds no row.
        let flushed = columns.flushed_rows(key);
        let now = flushed.as_ref().map_or(0, |rows| rows.sequence);
        let last = self.0.replace(now);
        match (last, flushed.and_then(|rows| rows.rows)) {
            (Some(last), _) if last == now => Changes::None,
            (Some(last), Some(rows)) if last + 1 == now => Changes::Rows(rows),
            _ => Changes::Unknown,
        }
    }
}

/// The objects something is placed by: each instance's owner and all it is
/// parented to, counted, so an object stays while anything needs it.
#[derive(Default)]
struct Chains {
    objects: HashMap<u32, Link>,
}

struct Link {
    /// The instances on the object and the watched objects parented to it.
    needed_by: u32,
    /// Its parent, or [`NOTHING`].
    parent: u32,
}

impl Chains {
    fn need(&mut self, mut object: u32, parent_of: &dyn Fn(u32) -> u32) {
        while object != NOTHING {
            if let Some(link) = self.objects.get_mut(&object) {
                link.needed_by += 1;
                return;
            }
            let parent = parent_of(object);
            self.objects.insert(
                object,
                Link {
                    needed_by: 1,
                    parent,
                },
            );
            object = parent;
        }
    }

    fn release(&mut self, mut object: u32) {
        while object != NOTHING {
            let Some(link) = self.objects.get_mut(&object) else {
                return;
            };
            link.needed_by -= 1;
            if link.needed_by > 0 {
                return;
            }
            let parent = link.parent;
            self.objects.remove(&object);
            object = parent;
        }
    }

    /// `object`'s parent link may have changed.
    fn reparent(&mut self, object: u32, parent_of: &dyn Fn(u32) -> u32) {
        let Some(link) = self.objects.get_mut(&object) else {
            return;
        };
        let parent = parent_of(object);
        let before = std::mem::replace(&mut link.parent, parent);
        if before != parent {
            self.need(parent, parent_of);
            self.release(before);
        }
    }

    /// Whether any of `rows` (ascending) is watched.
    fn any_of(&self, rows: &[u32]) -> bool {
        if rows.len() <= self.objects.len() {
            rows.iter().any(|row| self.objects.contains_key(row))
        } else {
            self.objects
                .keys()
                .any(|object| rows.binary_search(object).is_ok())
        }
    }
}

/// A column of a kind's component rows, keyed by the instance entity.
struct Source {
    key: BufferKey,
    followed: Followed,
    /// The object each instance (a row that is not all zero: a departed or
    /// another kind's instance has that) sits on, or [`NOTHING`].
    instances: HashMap<u32, u32>,
}

/// See the [module docs](self).
pub struct PlacementWatch {
    keys: PlacementKeys,
    sources: Vec<Source>,
    chains: Chains,
    owners: Followed,
    hidden: Followed,
    transforms: Followed,
    parents: Followed,
    frames: Followed,
    /// The columns followed: another scene's start over. `None` where the
    /// scene has none the watch can follow.
    columns: Option<AuthoredColumns>,
    links_generation: u64,
    moves_generation: u64,
}

impl PlacementWatch {
    /// The watch of a join that places the instances in `sources` (columns
    /// keyed by the instance entity, zero where there is none).
    pub fn new(keys: PlacementKeys, sources: impl IntoIterator<Item = BufferKey>) -> Self {
        let mut unique: Vec<Source> = Vec::new();
        for key in sources {
            if unique.iter().all(|source| source.key != key) {
                unique.push(Source {
                    key,
                    followed: Followed::default(),
                    instances: HashMap::new(),
                });
            }
        }
        Self {
            keys,
            sources: unique,
            chains: Chains::default(),
            owners: Followed::default(),
            hidden: Followed::default(),
            transforms: Followed::default(),
            parents: Followed::default(),
            frames: Followed::default(),
            columns: None,
            links_generation: 0,
            moves_generation: 0,
        }
    }

    /// Take in what changed: once a frame, before [`links`](Self::links) and
    /// [`moves`](Self::moves).
    pub fn follow(&mut self, inputs: &SceneBufferProjection) {
        let Some(columns) = inputs.authored() else {
            self.columns = None;
            return;
        };
        if self
            .columns
            .as_ref()
            .is_none_or(|last| !last.same_scene(columns))
        {
            *self = Self {
                links_generation: self.links_generation,
                moves_generation: self.moves_generation,
                columns: Some(columns.clone()),
                ..Self::new(self.keys, self.sources.iter().map(|source| source.key))
            };
        }
        if !self.follow_columns(columns, inputs) {
            self.columns = None;
        }
    }

    /// `rows` (the owner links or the visibility) as this join's input: its
    /// content generation moves only when an instance of the join changes
    /// owner or an object it is placed by is shown or hidden. As they are
    /// where the scene has no columns to follow.
    pub fn links(&self, rows: Option<&BufferHandle>) -> Option<BufferHandle> {
        self.as_input(rows, self.links_generation)
    }

    /// `rows` (the transforms or the objects' spaces) as this join's input:
    /// its content generation moves only when an object the join places by,
    /// or anything that is parented to, does.
    pub fn moves(&self, rows: Option<&BufferHandle>) -> Option<BufferHandle> {
        self.as_input(rows, self.moves_generation)
    }

    fn as_input(&self, rows: Option<&BufferHandle>, generation: u64) -> Option<BufferHandle> {
        let mut rows = rows?.clone();
        if self.columns.is_some() {
            rows.content_generation = generation;
        }
        Some(rows)
    }

    /// False when a source is not an authored column.
    fn follow_columns(
        &mut self,
        columns: &AuthoredColumns,
        inputs: &SceneBufferProjection,
    ) -> bool {
        let owner_rows = self.keys.owners;
        let owner_of = |instance: u32| {
            let mut owner = NOTHING;
            columns.visit_rows(owner_rows, instance..instance + 1, &mut |_, row| {
                // `Owner` in scene_join_common.wgsl.
                if word(row, 2) != 0 {
                    owner = word(row, 0);
                }
            });
            owner
        };
        let parent_of = |object: u32| {
            let mut parent = 0;
            columns.visit_rows(OBJECT_PARENTS_KEY, object..object + 1, &mut |_, row| {
                parent = word(row, 0);
            });
            parent.wrapping_sub(1)
        };

        for source in &mut self.sources {
            let chains = &mut self.chains;
            let instances = &mut source.instances;
            // Looked at first and placed after: a visit holds its column.
            let mut looked_at: Vec<(u32, bool)> = Vec::new();
            let mut look = |instance: u32, row: &[u8]| {
                let present = row.iter().any(|byte| *byte != 0);
                if present || instances.contains_key(&instance) {
                    looked_at.push((instance, present));
                }
            };
            match source.followed.changes(columns, source.key) {
                Changes::None => {}
                Changes::Rows(rows) => {
                    for &row in rows.iter() {
                        columns.visit_rows(source.key, row..row + 1, &mut look);
                    }
                }
                Changes::Unknown => {
                    let column = columns.visit_rows(source.key, 0..u32::MAX, &mut look);
                    if !column && inputs.contains(source.key) {
                        return false;
                    }
                }
            }
            for (instance, present) in looked_at {
                let (owner, before) = if present {
                    let owner = owner_of(instance);
                    (owner, instances.insert(instance, owner))
                } else {
                    (NOTHING, instances.remove(&instance))
                };
                let before = before.unwrap_or(NOTHING);
                if before != owner {
                    chains.need(owner, &parent_of);
                    chains.release(before);
                }
            }
        }

        let owners = self.owners.changes(columns, owner_rows);
        let mut relinked = matches!(owners, Changes::Unknown);
        for source in &mut self.sources {
            let chains = &mut self.chains;
            let mut check = |instance: u32, owner: &mut u32| {
                let before = std::mem::replace(owner, owner_of(instance));
                if before != *owner {
                    chains.need(*owner, &parent_of);
                    chains.release(before);
                }
            };
            match &owners {
                Changes::None => {}
                Changes::Rows(rows) => {
                    for row in rows.iter() {
                        if let Some(owner) = source.instances.get_mut(row) {
                            relinked = true;
                            check(*row, owner);
                        }
                    }
                }
                Changes::Unknown => {
                    for (instance, owner) in &mut source.instances {
                        check(*instance, owner);
                    }
                }
            }
        }

        let mut moved = false;
        match self.parents.changes(columns, OBJECT_PARENTS_KEY) {
            Changes::None => {}
            Changes::Rows(rows) => {
                moved |= self.chains.any_of(&rows);
                for &row in rows.iter() {
                    self.chains.reparent(row, &parent_of);
                }
            }
            Changes::Unknown => {
                moved = true;
                let watched: Vec<u32> = self.chains.objects.keys().copied().collect();
                for object in watched {
                    self.chains.reparent(object, &parent_of);
                }
            }
        }
        let chains = &self.chains;
        let written = |followed: &mut Followed, key| match followed.changes(columns, key) {
            Changes::None => false,
            Changes::Rows(rows) => chains.any_of(&rows),
            Changes::Unknown => true,
        };
        relinked |= written(&mut self.hidden, self.keys.hidden);
        moved |= written(&mut self.transforms, self.keys.transforms);
        moved |= written(&mut self.frames, OBJECT_FRAMES_KEY);
        self.links_generation += u64::from(relinked);
        self.moves_generation += u64::from(moved);
        true
    }
}

fn word(row: &[u8], index: usize) -> u32 {
    let at = index * 4;
    u32::from_ne_bytes(row[at..at + 4].try_into().expect("a word"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn watched(chains: &Chains) -> Vec<u32> {
        let objects: BTreeSet<u32> = chains.objects.keys().copied().collect();
        objects.into_iter().collect()
    }

    #[test]
    fn an_object_stays_while_an_instance_or_a_child_needs_it() {
        // 3 on 2 on 1; 4 on 1.
        let parent_of = |object: u32| match object {
            3 => 2,
            2 | 4 => 1,
            _ => NOTHING,
        };
        let mut chains = Chains::default();
        chains.need(3, &parent_of);
        chains.need(3, &parent_of);
        chains.need(4, &parent_of);
        assert_eq!(watched(&chains), [1, 2, 3, 4]);
        chains.release(3);
        assert_eq!(watched(&chains), [1, 2, 3, 4], "another instance is on it");
        chains.release(3);
        assert_eq!(watched(&chains), [1, 4]);
        chains.release(4);
        assert!(watched(&chains).is_empty());
    }

    #[test]
    fn a_new_parent_replaces_the_old_ones_chain() {
        let before = |object: u32| match object {
            3 => 2,
            2 => 1,
            _ => NOTHING,
        };
        let after = |object: u32| match object {
            3 => 8,
            2 => 1,
            8 => 9,
            _ => NOTHING,
        };
        let mut chains = Chains::default();
        chains.need(3, &before);
        chains.reparent(5, &after);
        chains.reparent(3, &after);
        assert_eq!(watched(&chains), [3, 8, 9]);
        chains.release(3);
        assert!(watched(&chains).is_empty());
    }

    #[test]
    fn a_move_is_found_whichever_list_is_shorter() {
        let mut chains = Chains::default();
        for object in [4, 90] {
            chains.need(object, &|_| NOTHING);
        }
        assert!(chains.any_of(&[90]));
        assert!(!chains.any_of(&[5]));
        assert!(chains.any_of(&[1, 2, 3, 4, 5]));
        assert!(!chains.any_of(&[1, 2, 3, 5, 89]));
        assert!(!Chains::default().any_of(&[1]));
    }
}
