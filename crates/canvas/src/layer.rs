//! Sparse-tile raster layer definition and blend modes.

use crate::tile::{SparseTileGrid, TilePool};

/// Layer blend modes for composite rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Add,
    Overlay,
}

impl BlendMode {
    pub const ALL: [BlendMode; 5] = [
        BlendMode::Normal,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Add,
        BlendMode::Overlay,
    ];

    pub fn to_u32(&self) -> u32 {
        match self {
            Self::Normal => 0,
            Self::Multiply => 1,
            Self::Screen => 2,
            Self::Add => 3,
            Self::Overlay => 4,
        }
    }

    pub fn from_u32(val: u32) -> Self {
        match val {
            1 => Self::Multiply,
            2 => Self::Screen,
            3 => Self::Add,
            4 => Self::Overlay,
            _ => Self::Normal,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Multiply => "Multiply",
            Self::Screen => "Screen",
            Self::Add => "Add",
            Self::Overlay => "Overlay",
        }
    }

    pub fn from_name(name: &str) -> Self {
        match name {
            "Multiply" => Self::Multiply,
            "Screen" => Self::Screen,
            "Add" => Self::Add,
            "Overlay" => Self::Overlay,
            _ => Self::Normal,
        }
    }
}

/// Lightweight snapshot of layer properties for UI models.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerMetadata {
    pub id: u32,
    pub name: String,
    pub visible: bool,
    pub opacity: f32,
    pub blend_mode: BlendMode,
}

/// A single raster layer backed by sparse `256 × 256` `Rgba16Float` GPU tiles.
///
/// Unpainted tiles occupy zero GPU memory.
pub struct Layer {
    pub id: u32,
    pub name: String,
    pub visible: bool,
    pub opacity: f32,
    pub blend_mode: BlendMode,
    pub tiles: SparseTileGrid,
}

impl Layer {
    /// Creates an empty sparse layer (allocates zero GPU tiles initially).
    pub fn new(id: u32, name: String) -> Self {
        Self {
            id,
            name,
            visible: true,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            tiles: SparseTileGrid::new(),
        }
    }

    /// Clears all tiles in this layer, returning uniquely owned ones to `pool`.
    pub fn clear(&mut self, pool: &mut TilePool) {
        self.tiles.clear_into_pool(pool);
    }

    pub fn metadata(&self) -> LayerMetadata {
        LayerMetadata {
            id: self.id,
            name: self.name.clone(),
            visible: self.visible,
            opacity: self.opacity,
            blend_mode: self.blend_mode,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_blend_mode_roundtrip() {
        for mode in BlendMode::ALL {
            let s = mode.name();
            assert_eq!(BlendMode::from_name(s), mode);
            let id = mode.to_u32();
            assert_eq!(BlendMode::from_u32(id), mode);
        }
    }
}
