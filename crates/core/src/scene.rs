use std::sync::Arc;

use bevy_ecs::component::Component;
use bevy_ecs::hierarchy::{ChildOf, Children};
use bevy_ecs::query::Without;
use bevy_ecs::resource::Resource;
use bevy_ecs::world::World;
use glam::{Mat4, Vec3};

pub use bevy_ecs::entity::Entity;

use crate::{Material, Mesh, Transform};

/// A node's world-space transform, recomputed every `Scene::update()` from
/// its local `Transform` and its parent's `WorldMatrix` (or `Mat4::
/// IDENTITY` for a root). Separate from `Transform` the same way bevy's
/// own `GlobalTransform` is separate from `Transform` -- one is authored,
/// the other is derived.
#[derive(Component, Clone, Copy, Debug)]
pub struct WorldMatrix(pub Mat4);

/// A node's geometry. `Arc`, not `Rc` -- components must be `Send + Sync`.
#[derive(Component, Clone)]
pub struct MeshRef(pub Arc<Mesh>);

/// The currently-selected entity, if any. One per `Scene` -- multi-select
/// is a follow-up, not implemented here.
#[derive(Resource, Default)]
struct Selection(Option<Entity>);

/// How much brighter the selected entity's tint renders, relative to its
/// authored `Material::tint`. Values above 1.0 just clamp when written to
/// the framebuffer, so no extra clamping code is needed here.
const SELECTION_HIGHLIGHT: f32 = 1.6;

/// A hierarchical scene graph, backed by `bevy_ecs`. Parent/child comes
/// from `bevy_ecs`'s own built-in `ChildOf`/`Children` relationship
/// (`bevy_ecs::hierarchy`) -- inserting `ChildOf(parent)` on a child
/// automatically maintains `Children` on the parent. `update()` still does
/// its own top-down world-matrix walk (same logic as before the ECS
/// switch); `bevy_ecs` itself has no spatial semantics, only the entity/
/// component storage and the hierarchy relationship.
pub struct Scene {
    world: World,
}

impl Default for Scene {
    fn default() -> Self {
        let mut world = World::new();
        world.insert_resource(Selection::default());
        Self { world }
    }
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    /// Spawns a new root-level node (no parent).
    pub fn spawn(&mut self, name: impl Into<String>) -> Entity {
        self.world
            .spawn((Name(name.into()), Transform::default(), WorldMatrix(Mat4::IDENTITY)))
            .id()
    }

    /// Spawns a new node parented under `parent`.
    pub fn spawn_child(&mut self, parent: Entity, name: impl Into<String>) -> Entity {
        self.world
            .spawn((
                Name(name.into()),
                Transform::default(),
                WorldMatrix(Mat4::IDENTITY),
                ChildOf(parent),
            ))
            .id()
    }

    pub fn set_transform(&mut self, entity: Entity, transform: Transform) {
        if let Ok(mut e) = self.world.get_entity_mut(entity) {
            e.insert(transform);
        }
    }

    /// A renderable node needs a `Material` to be picked up by `renderables`
    /// -- if one hasn't been set yet, this gives it the default (white
    /// tint, i.e. render the mesh's own baked colors unchanged).
    pub fn set_mesh(&mut self, entity: Entity, mesh: Arc<Mesh>) {
        if let Ok(mut e) = self.world.get_entity_mut(entity) {
            e.insert(MeshRef(mesh));
            if !e.contains::<Material>() {
                e.insert(Material::default());
            }
        }
    }

    pub fn set_material(&mut self, entity: Entity, material: Material) {
        if let Ok(mut e) = self.world.get_entity_mut(entity) {
            e.insert(material);
        }
    }

    pub fn select(&mut self, entity: Option<Entity>) {
        self.world.resource_mut::<Selection>().0 = entity;
    }

    pub fn selected(&self) -> Option<Entity> {
        self.world.resource::<Selection>().0
    }

    /// Recomputes every node's `WorldMatrix` from its local `Transform`
    /// and its parent's `WorldMatrix`, walking down from the roots (nodes
    /// with no `ChildOf`). Unconditional full recompute every call, same
    /// as before the ECS switch -- still a correctness-over-optimization
    /// choice at this object count, not a regression.
    pub fn update(&mut self) {
        let roots: Vec<Entity> = self
            .world
            .query_filtered::<Entity, Without<ChildOf>>()
            .iter(&self.world)
            .collect();
        for root in roots {
            self.propagate(root, Mat4::IDENTITY);
        }
    }

    fn propagate(&mut self, entity: Entity, parent_world: Mat4) {
        let local = self
            .world
            .get::<Transform>(entity)
            .map(Transform::matrix)
            .unwrap_or(Mat4::IDENTITY);
        let world_matrix = parent_world * local;
        if let Some(mut wm) = self.world.get_mut::<WorldMatrix>(entity) {
            wm.0 = world_matrix;
        }

        let children: Vec<Entity> = self
            .world
            .get::<Children>(entity)
            .map(|children| children.iter().copied().collect())
            .unwrap_or_default();
        for child in children {
            self.propagate(child, world_matrix);
        }
    }

    /// Every renderable node's mesh, effective tint (authored `Material::
    /// tint`, boosted if selected), and world matrix. Owned `Vec`, not a
    /// borrowing iterator -- `World::query` needs `&mut World` even to
    /// read, so this can't lazily borrow `&self.world` across calls the
    /// way the pre-ECS `iter_renderable` did.
    pub fn renderables(&mut self) -> Vec<(Arc<Mesh>, Vec3, Mat4)> {
        let selected = self.selected();
        let mut query = self.world.query::<(Entity, &MeshRef, &Material, &WorldMatrix)>();
        query
            .iter(&self.world)
            .map(|(entity, mesh_ref, material, world_matrix)| {
                let mut tint = material.tint;
                if Some(entity) == selected {
                    tint *= SELECTION_HIGHLIGHT;
                }
                (mesh_ref.0.clone(), tint, world_matrix.0)
            })
            .collect()
    }
}

/// Kept for future tooling (an outliner, debug prints, ...); not read by
/// anything yet.
#[derive(Component)]
#[allow(dead_code)]
struct Name(String);
