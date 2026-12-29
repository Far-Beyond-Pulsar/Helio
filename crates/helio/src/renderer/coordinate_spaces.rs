//! The frame's coordinate-space table on the GPU (`helio_core::frame_inputs`):
//! slot 0 the frame's own space (identity), then the host's spaces (rigid
//! frames, placed sublevels), current and previous frame. The renderer owns
//! it because it is the frame's: every kind's culling and drawers place
//! their content by an instance's space through it, whichever plugins are
//! present.

use glam::{DVec3, Mat4};
use wgpu::util::DeviceExt;

/// Slots the table holds (an instance's space is 8 bits).
pub const COORDINATE_SPACE_SLOTS: usize = 256;

/// One slot of [`Renderer::set_coordinate_spaces`](super::Renderer::set_coordinate_spaces).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoordinateSpace {
    /// Takes the space to the frame, relative to its world origin.
    pub matrix: Mat4,
    /// Whose space it is, unique within one world: tells it from the next one
    /// given the slot. A slot without an owner has no motion.
    pub owner: Option<u64>,
}

/// `matrix`, relative to one world origin, relative to the origin `shift`
/// further on.
fn rebased(mut matrix: Mat4, shift: DVec3) -> Mat4 {
    let position = matrix.w_axis.truncate().as_dvec3() - shift;
    matrix.w_axis = position.as_vec3().extend(1.0);
    matrix
}

/// Every slot as the two buffers hold it.
struct SpaceSlots {
    current: Vec<Mat4>,
    previous: Vec<Mat4>,
    owners: Vec<Option<u64>>,
    /// The world origin `current` is relative to.
    origin: DVec3,
}

/// Which buffers a frame has to write.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Changed {
    current: bool,
    previous: bool,
}

impl SpaceSlots {
    fn new() -> Self {
        let mut slots = vec![Mat4::ZERO; COORDINATE_SPACE_SLOTS];
        slots[0] = Mat4::IDENTITY;
        Self {
            current: slots.clone(),
            previous: slots,
            owners: vec![None; COORDINATE_SPACE_SLOTS],
            origin: DVec3::ZERO,
        }
    }

    /// Goes on to a frame about `origin` with `spaces` from slot 1. The last
    /// matrices are moved to that origin, so the origin's own step is no
    /// motion; a slot another space had last frame has none either.
    fn advance(&mut self, spaces: &[CoordinateSpace], origin: DVec3) -> Changed {
        let shift = origin - self.origin;
        self.origin = origin;
        let mut changed = Changed::default();
        for slot in 1..COORDINATE_SPACE_SLOTS {
            let space = spaces.get(slot - 1).copied().unwrap_or(CoordinateSpace {
                matrix: Mat4::ZERO,
                owner: None,
            });
            let previous = if space.owner.is_some() && self.owners[slot] == space.owner {
                rebased(self.current[slot], shift)
            } else {
                space.matrix
            };
            changed.current |= self.current[slot] != space.matrix;
            changed.previous |= self.previous[slot] != previous;
            self.current[slot] = space.matrix;
            self.previous[slot] = previous;
            self.owners[slot] = space.owner;
        }
        changed
    }
}

pub(crate) struct CoordinateSpaceTable {
    current: wgpu::Buffer,
    previous: wgpu::Buffer,
    slots: SpaceSlots,
}

impl CoordinateSpaceTable {
    pub fn new(device: &wgpu::Device) -> Self {
        let slots = SpaceSlots::new();
        let buffer = |label: &str, contents: &[Mat4]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(contents),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
        };
        Self {
            current: buffer("Coordinate Spaces", &slots.current),
            previous: buffer("Coordinate Spaces (previous frame)", &slots.previous),
            slots,
        }
    }

    /// Uploads `spaces` (the host's, slot 1 on) for this frame, which is
    /// relative to `origin`.
    pub fn upload(&mut self, queue: &wgpu::Queue, spaces: &[CoordinateSpace], origin: DVec3) {
        let changed = self.slots.advance(spaces, origin);
        if changed.current {
            queue.write_buffer(&self.current, 0, bytemuck::cast_slice(&self.slots.current));
        }
        if changed.previous {
            queue.write_buffer(
                &self.previous,
                0,
                bytemuck::cast_slice(&self.slots.previous),
            );
        }
    }

    /// This frame's table and the previous frame's.
    pub fn buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.current, &self.previous)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::WORLD_ORIGIN_CELL;
    use glam::{DMat4, DQuat, Vec3};

    /// A point of a space, metres from its zero.
    const POINT: Vec3 = Vec3::new(3.0, -2.0, 5.0);
    /// The rounding of f32 coordinates within a few cells of the origin.
    const ROUNDING: f32 = 1e-3;

    fn step() -> DVec3 {
        DVec3::new(WORLD_ORIGIN_CELL, 0.0, -WORLD_ORIGIN_CELL)
    }

    fn pose(degrees: f64, position: DVec3) -> DMat4 {
        DMat4::from_rotation_translation(DQuat::from_rotation_y(degrees.to_radians()), position)
    }

    /// `world` (a space to the world) for a frame about `origin`.
    fn placed(owner: u64, world: DMat4, origin: DVec3) -> CoordinateSpace {
        CoordinateSpace {
            matrix: (DMat4::from_translation(-origin) * world).as_mat4(),
            owner: Some(owner),
        }
    }

    /// How far slot 1 moves `point` in the frame, given where it was.
    fn motion(slots: &SpaceSlots, point: Vec3, was: Vec3) -> Vec3 {
        slots.current[1].transform_point3(point) - slots.previous[1].transform_point3(was)
    }

    #[test]
    fn an_origin_step_is_no_motion_of_a_still_frame() {
        let world = pose(30.0, DVec3::new(900.0, 4.0, -700.0));
        let mut slots = SpaceSlots::new();
        slots.advance(&[placed(7, world, DVec3::ZERO)], DVec3::ZERO);
        slots.advance(&[placed(7, world, step())], step());
        let moved = motion(&slots, POINT, POINT);
        assert!(moved.length() < ROUNDING, "{moved}");
    }

    #[test]
    fn a_frame_that_moves_as_the_origin_steps_has_only_its_own_motion() {
        let before = pose(30.0, DVec3::new(900.0, 4.0, -700.0));
        let after = pose(50.0, DVec3::new(902.0, 4.5, -701.0));
        let mut slots = SpaceSlots::new();
        slots.advance(&[placed(7, before, DVec3::ZERO)], DVec3::ZERO);
        slots.advance(&[placed(7, after, step())], step());
        let point = POINT.as_dvec3();
        let own = after.transform_point3(point) - before.transform_point3(point);
        let moved = motion(&slots, POINT, POINT);
        assert!(moved.distance(own.as_vec3()) < ROUNDING, "{moved} {own}");
    }

    #[test]
    fn a_space_given_a_slot_starts_without_motion() {
        let old = placed(7, pose(0.0, DVec3::new(10.0, 0.0, 0.0)), DVec3::ZERO);
        let new = placed(8, pose(45.0, DVec3::new(400.0, 0.0, 30.0)), DVec3::ZERO);
        // The slot's first space, then the next one it is given to.
        let mut slots = SpaceSlots::new();
        slots.advance(&[old], DVec3::ZERO);
        assert_eq!(slots.previous[1], old.matrix);
        slots.advance(&[new], DVec3::ZERO);
        assert_eq!(slots.previous[1], new.matrix);
        // The same in the frame of a step, and one that was empty between.
        let stepped = placed(9, pose(0.0, DVec3::new(1500.0, 0.0, 0.0)), step());
        slots.advance(&[stepped], step());
        assert_eq!(slots.previous[1], stepped.matrix);
        slots.advance(&[], step());
        slots.advance(&[placed(9, DMat4::IDENTITY, step())], step());
        assert_eq!(slots.previous[1], slots.current[1]);
        // Nor has one that names no owner.
        let unnamed = CoordinateSpace {
            owner: None,
            ..stepped
        };
        slots.advance(&[unnamed], step());
        slots.advance(&[CoordinateSpace { owner: None, ..old }], DVec3::ZERO);
        assert_eq!(slots.previous[1], old.matrix);
    }

    #[test]
    fn the_frame_after_a_change_brings_the_previous_table_level() {
        let world = pose(30.0, DVec3::new(900.0, 4.0, -700.0));
        let moved = pose(30.0, DVec3::new(901.0, 4.0, -700.0));
        let mut slots = SpaceSlots::new();
        slots.advance(&[placed(7, world, DVec3::ZERO)], DVec3::ZERO);
        let space = [placed(7, moved, step())];
        slots.advance(&space, step());
        assert_ne!(slots.previous[1], slots.current[1]);
        let after = slots.advance(&space, step());
        assert_eq!(slots.previous, slots.current);
        assert!(after.previous && !after.current, "{after:?}");
        let still = slots.advance(&space, step());
        assert_eq!(still, Changed::default(), "nothing is written again");
    }

    /// The origin can step while the host's matrices stay as they are: the
    /// space went along with it.
    #[test]
    fn a_step_moves_the_previous_table_under_an_unchanged_one() {
        let space = [placed(7, pose(30.0, DVec3::X), DVec3::ZERO)];
        let mut slots = SpaceSlots::new();
        slots.advance(&space, DVec3::ZERO);
        let changed = slots.advance(&space, step());
        assert!(changed.previous && !changed.current, "{changed:?}");
        let moved = motion(&slots, POINT, POINT);
        assert!(moved.distance(step().as_vec3()) < ROUNDING, "{moved}");
    }
}
