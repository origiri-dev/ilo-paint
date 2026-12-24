//! The colors painted with, for picking one again.

/// How many colors are remembered.
const CAPACITY: usize = 128;

/// The colors painted with, the latest first, each once. Colors are RGBA in
/// 8 bits, as they are shown and picked.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ColorHistory {
    colors: Vec<[u8; 4]>,
}

impl ColorHistory {
    pub fn colors(&self) -> &[[u8; 4]] {
        &self.colors
    }

    /// Records that `color` (0..=1 per channel) was painted with. Returns
    /// whether that changed anything.
    pub fn painted_with(&mut self, color: [f32; 4]) -> bool {
        let color = color.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
        if self.colors.first() == Some(&color) {
            return false;
        }
        self.colors.retain(|c| *c != color);
        self.colors.insert(0, color);
        self.colors.truncate(CAPACITY);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_latest_color_is_first_and_each_is_there_once() {
        let mut history = ColorHistory::default();
        let (red, blue) = ([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
        assert!(history.painted_with(red));
        assert!(!history.painted_with(red), "nothing changed");
        assert!(history.painted_with(blue));
        assert!(history.painted_with(red));
        assert_eq!(history.colors(), [[255, 0, 0, 255], [0, 0, 255, 255]]);
    }

    #[test]
    fn the_oldest_colors_are_forgotten() {
        let mut history = ColorHistory::default();
        for i in 0..200 {
            history.painted_with([i as f32 / 255.0, 0.0, 0.0, 1.0]);
        }
        assert_eq!(history.colors().len(), CAPACITY);
        assert_eq!(history.colors()[0][0], 199);
    }
}
