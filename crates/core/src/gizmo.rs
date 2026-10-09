//! A translate-only viewport gizmo: three colored axis handles drawn at a
//! selected entity's world position, draggable to move it along world
//! X/Y/Z. Pure geometry/math -- no `Entity`/ECS knowledge here, that
//! orchestration lives in `Scene` (the only module that uses this one).

use std::sync::Arc;

use glam::{Mat4, Vec3};

use crate::mesh::Vertex;
use crate::scene::ray_triangle;
use crate::{Mesh, Renderable};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GizmoAxis {
    X,
    Y,
    Z,
}

impl GizmoAxis {
    pub(crate) const ALL: [GizmoAxis; 3] = [GizmoAxis::X, GizmoAxis::Y, GizmoAxis::Z];

    pub(crate) fn direction(self) -> Vec3 {
        match self {
            GizmoAxis::X => Vec3::X,
            GizmoAxis::Y => Vec3::Y,
            GizmoAxis::Z => Vec3::Z,
        }
    }

    fn color(self) -> [f32; 3] {
        match self {
            GizmoAxis::X => [1.0, 0.0, 0.0],
            GizmoAxis::Y => [0.0, 1.0, 0.0],
            GizmoAxis::Z => [0.0, 0.0, 1.0],
        }
    }

    /// `(perp_a, perp_b, axis)` as a cyclic permutation of `(X, Y, Z)` --
    /// always the same handedness as `(X, Y, Z)` itself, so `box_vertices`
    /// below never needs to special-case winding per axis.
    fn basis(self) -> (Vec3, Vec3, Vec3) {
        match self {
            GizmoAxis::X => (Vec3::Y, Vec3::Z, Vec3::X),
            GizmoAxis::Y => (Vec3::Z, Vec3::X, Vec3::Y),
            GizmoAxis::Z => (Vec3::X, Vec3::Y, Vec3::Z),
        }
    }
}

const SHAFT_HALF_WIDTH: f32 = 0.025;
const SHAFT_END: f32 = 0.75;
const CAP_HALF_WIDTH: f32 = 0.06;
const CAP_END: f32 = 0.95;

/// One box spanning `axis_range` along `axis`, `+-half_a`/`+-half_b` along
/// `perp_a`/`perp_b` -- the same 8-corner/12-triangle structure as
/// `Mesh::cube`'s `LOCAL_CUBE`, just with a generalized (non-unit,
/// possibly offset) basis instead of raw X/Y/Z. Requires `(perp_a,
/// perp_b, axis)` to be right-handed and orthonormal for the winding to
/// come out correct.
fn box_vertices(
    axis: Vec3,
    perp_a: Vec3,
    perp_b: Vec3,
    axis_range: (f32, f32),
    half_a: f32,
    half_b: f32,
    color: [f32; 3],
) -> Vec<Vertex> {
    let near = axis * axis_range.0;
    let far = axis * axis_range.1;
    let corner = |along: Vec3, sa: f32, sb: f32| along + perp_a * (sa * half_a) + perp_b * (sb * half_b);
    let p0 = corner(far, -1.0, -1.0);
    let p1 = corner(far, 1.0, -1.0);
    let p2 = corner(far, 1.0, 1.0);
    let p3 = corner(far, -1.0, 1.0);
    let p4 = corner(near, -1.0, -1.0);
    let p5 = corner(near, 1.0, -1.0);
    let p6 = corner(near, 1.0, 1.0);
    let p7 = corner(near, -1.0, 1.0);
    let faces: [[Vec3; 3]; 12] = [
        [p0, p1, p2], [p0, p2, p3], // far cap (+axis)
        [p4, p6, p5], [p4, p7, p6], // near cap (-axis)
        [p1, p6, p2], [p1, p5, p6], // +perp_a side
        [p0, p7, p4], [p0, p3, p7], // -perp_a side
        [p3, p2, p6], [p3, p6, p7], // +perp_b side
        [p0, p5, p1], [p0, p4, p5], // -perp_b side
    ];
    faces
        .into_iter()
        .flatten()
        .map(|position| Vertex { position: position.into(), color, uv: [0.0, 0.0] })
        .collect()
}

/// A thin shaft plus a wider end cap, both along `axis` -- an arrow
/// handle, not a true cube. `uv` is `[0.0, 0.0]` on every vertex so it
/// samples one flat texel of whatever default texture is bound, the same
/// trick the UV-less pyramid fixture already relies on (see
/// `Mesh::load_gltf`) -- no dedicated gizmo texture/material needed.
fn arrow_mesh(axis: GizmoAxis) -> Mesh {
    let (perp_a, perp_b, axis_dir) = axis.basis();
    let color = axis.color();
    let mut vertices = box_vertices(axis_dir, perp_a, perp_b, (0.0, SHAFT_END), SHAFT_HALF_WIDTH, SHAFT_HALF_WIDTH, color);
    vertices.extend(box_vertices(axis_dir, perp_a, perp_b, (SHAFT_END, CAP_END), CAP_HALF_WIDTH, CAP_HALF_WIDTH, color));
    Mesh { vertices }
}

pub(crate) struct Gizmo {
    meshes: [Arc<Mesh>; 3],
}

impl Gizmo {
    pub(crate) fn new() -> Self {
        Self { meshes: GizmoAxis::ALL.map(|axis| Arc::new(arrow_mesh(axis))) }
    }

    pub(crate) fn renderables(&self, origin: Vec3) -> Vec<Renderable> {
        self.meshes
            .iter()
            .map(|mesh| Renderable {
                mesh: mesh.clone(),
                tint: Vec3::ONE,
                world: Mat4::from_translation(origin),
                texture: None,
                // The gizmo must stay visible even when it's behind the
                // object it's attached to -- see `rafgra-viewport`'s
                // overlay pipeline.
                always_on_top: true,
            })
            .collect()
    }

    /// Per-triangle Moller-Trumbore against each axis's mesh, offsetting
    /// local positions by `origin` directly (no inverse-matrix needed --
    /// the gizmo's world transform is a pure translation). Returns the
    /// nearest axis hit, if any.
    pub(crate) fn pick(&self, origin: Vec3, ray_origin: Vec3, ray_dir: Vec3) -> Option<GizmoAxis> {
        let mut best: Option<(GizmoAxis, f32)> = None;
        for (axis, mesh) in GizmoAxis::ALL.into_iter().zip(&self.meshes) {
            for tri in mesh.vertices.chunks_exact(3) {
                let v0 = Vec3::from(tri[0].position) + origin;
                let v1 = Vec3::from(tri[1].position) + origin;
                let v2 = Vec3::from(tri[2].position) + origin;
                if let Some(t) = ray_triangle(ray_origin, ray_dir, v0, v1, v2) {
                    if best.map(|(_, best_t)| t < best_t).unwrap_or(true) {
                        best = Some((axis, t));
                    }
                }
            }
        }
        best.map(|(axis, _)| axis)
    }
}

/// The plane containing the axis line through `origin`, oriented to face
/// the camera (`eye`) as much as possible -- keeps the ray/plane
/// intersection used while dragging numerically stable across most view
/// angles. `None` when the camera looks straight down the axis (a known,
/// accepted limitation: dragging just stops responding until the view
/// angle changes).
pub(crate) fn drag_plane_normal(axis_dir: Vec3, eye: Vec3, origin: Vec3) -> Option<Vec3> {
    let eye_dir = (eye - origin).normalize_or_zero();
    let tangent = axis_dir.cross(eye_dir);
    if tangent.length_squared() < 1e-6 {
        return None;
    }
    Some(tangent.cross(axis_dir).normalize())
}

/// Intersects the ray with the plane (`plane_point`, `plane_normal`) and
/// returns the intersection's signed distance along `axis_dir` from
/// `plane_point`. `None` if the ray is parallel to the plane.
pub(crate) fn ray_axis_offset(
    ray_origin: Vec3,
    ray_dir: Vec3,
    plane_point: Vec3,
    axis_dir: Vec3,
    plane_normal: Vec3,
) -> Option<f32> {
    let denom = ray_dir.dot(plane_normal);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = (plane_point - ray_origin).dot(plane_normal) / denom;
    let hit = ray_origin + ray_dir * t;
    Some((hit - plane_point).dot(axis_dir))
}
