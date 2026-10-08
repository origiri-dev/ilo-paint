use bevy_ecs::component::Component;
use glam::Vec3;

/// An instance's appearance, separate from its geometry. `tint` multiplies
/// the mesh's own baked vertex colors in the renderer (see `rafgra-
/// viewport`'s push constant); `Default` is white (`Vec3::ONE`), i.e. no
/// change to how the mesh already looks.
///
/// This is also what the editor selection highlight uses -- `Scene::
/// renderables` boosts the *effective* tint for whichever entity is
/// currently selected, without touching this stored, authored value.
#[derive(Component, Clone, Copy, Debug)]
pub struct Material {
    pub tint: Vec3,
}

impl Default for Material {
    fn default() -> Self {
        Self { tint: Vec3::ONE }
    }
}
