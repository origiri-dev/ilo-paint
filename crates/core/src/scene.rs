use std::collections::HashMap;
use std::rc::Rc;

use glam::Mat4;

use crate::{Mesh, Transform};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct NodeId(u64);

struct Node {
    #[allow(dead_code)] // not read yet -- kept for debugging/future tooling (outliner, etc.)
    name: String,
    children: Vec<NodeId>,
    transform: Transform,
    mesh: Option<Rc<Mesh>>,
    world_matrix: Mat4,
}

/// A hierarchical scene graph: nodes have a local `Transform`, an optional
/// `Mesh`, and may parent other nodes. `update()` walks the hierarchy from
/// the roots and recomputes every node's world matrix unconditionally --
/// no dirty-flag tracking yet, since that's a performance optimization, not
/// a correctness requirement, at the handful-of-objects scale this is used
/// at today.
#[derive(Default)]
pub struct Scene {
    nodes: HashMap<NodeId, Node>,
    roots: Vec<NodeId>,
    next_id: u64,
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc_id(&mut self) -> NodeId {
        let id = NodeId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Spawns a new root-level node (no parent).
    pub fn spawn(&mut self, name: impl Into<String>) -> NodeId {
        let id = self.alloc_id();
        self.nodes.insert(
            id,
            Node {
                name: name.into(),
                children: Vec::new(),
                transform: Transform::default(),
                mesh: None,
                world_matrix: Mat4::IDENTITY,
            },
        );
        self.roots.push(id);
        id
    }

    /// Spawns a new node parented under `parent`.
    ///
    /// # Panics
    /// Panics if `parent` isn't a node in this scene.
    pub fn spawn_child(&mut self, parent: NodeId, name: impl Into<String>) -> NodeId {
        assert!(self.nodes.contains_key(&parent), "unknown parent node");
        let id = self.alloc_id();
        self.nodes.insert(
            id,
            Node {
                name: name.into(),
                children: Vec::new(),
                transform: Transform::default(),
                mesh: None,
                world_matrix: Mat4::IDENTITY,
            },
        );
        self.nodes.get_mut(&parent).unwrap().children.push(id);
        id
    }

    pub fn set_transform(&mut self, id: NodeId, transform: Transform) {
        if let Some(node) = self.nodes.get_mut(&id) {
            node.transform = transform;
        }
    }

    pub fn set_mesh(&mut self, id: NodeId, mesh: Rc<Mesh>) {
        if let Some(node) = self.nodes.get_mut(&id) {
            node.mesh = Some(mesh);
        }
    }

    /// Recomputes every node's world matrix from its local transform and
    /// its parent's world matrix, walking down from the roots.
    pub fn update(&mut self) {
        let roots = self.roots.clone();
        for root in roots {
            self.update_subtree(root, Mat4::IDENTITY);
        }
    }

    fn update_subtree(&mut self, id: NodeId, parent_world: Mat4) {
        let (world, children) = {
            let node = self.nodes.get_mut(&id).expect("scene graph node vanished");
            node.world_matrix = parent_world * node.transform.matrix();
            (node.world_matrix, node.children.clone())
        };
        for child in children {
            self.update_subtree(child, world);
        }
    }

    /// Yields every node that has a mesh, paired with its current world matrix.
    pub fn iter_renderable(&self) -> impl Iterator<Item = (&Mesh, Mat4)> {
        self.nodes
            .values()
            .filter_map(|node| node.mesh.as_deref().map(|mesh| (mesh, node.world_matrix)))
    }
}
