//! Flattened image export to PNG with optional background compositing.

use std::fs::File;
use std::io::{Cursor, Write};
use std::path::Path;

use image::{ImageBuffer, ImageFormat, Rgba};

use crate::error::ProjectError;

/// Configuration options for image export.
#[derive(Clone, Debug)]
pub struct ImageExportOptions {
    /// Optional solid background color `[r, g, b, a]` to composite under transparent pixels.
    /// If `None`, transparency is preserved in the output PNG.
    pub background_color: Option<[u8; 4]>,
}

impl Default for ImageExportOptions {
    fn default() -> Self {
        Self {
            background_color: None,
        }
    }
}

/// Exports raw RGBA8 pixels to an encoded PNG byte buffer.
pub fn export_canvas_to_png(
    rgba_pixels: &[u8],
    width: u32,
    height: u32,
    options: &ImageExportOptions,
) -> Result<Vec<u8>, ProjectError> {
    let expected_len = (width * height * 4) as usize;
    if rgba_pixels.len() != expected_len {
        return Err(ProjectError::InvalidProject(format!(
            "Pixel buffer size mismatch: expected {expected_len} bytes, got {}",
            rgba_pixels.len()
        )));
    }

    let processed_pixels: Vec<u8> = if let Some(bg) = options.background_color {
        let mut out = Vec::with_capacity(expected_len);
        let bg_r = bg[0] as f32 / 255.0;
        let bg_g = bg[1] as f32 / 255.0;
        let bg_b = bg[2] as f32 / 255.0;
        let bg_a = bg[3] as f32 / 255.0;

        for chunk in rgba_pixels.chunks_exact(4) {
            let src_r = chunk[0] as f32 / 255.0;
            let src_g = chunk[1] as f32 / 255.0;
            let src_b = chunk[2] as f32 / 255.0;
            let src_a = chunk[3] as f32 / 255.0;

            // Porter-Duff Over composite: src over bg
            let out_a = src_a + bg_a * (1.0 - src_a);
            if out_a > 1e-6 {
                let out_r = (src_r * src_a + bg_r * bg_a * (1.0 - src_a)) / out_a;
                let out_g = (src_g * src_a + bg_g * bg_a * (1.0 - src_a)) / out_a;
                let out_b = (src_b * src_a + bg_b * bg_a * (1.0 - src_a)) / out_a;

                out.push((out_r * 255.0).round().clamp(0.0, 255.0) as u8);
                out.push((out_g * 255.0).round().clamp(0.0, 255.0) as u8);
                out.push((out_b * 255.0).round().clamp(0.0, 255.0) as u8);
                out.push((out_a * 255.0).round().clamp(0.0, 255.0) as u8);
            } else {
                out.extend_from_slice(&[0, 0, 0, 0]);
            }
        }
        out
    } else {
        rgba_pixels.to_vec()
    };

    let img: ImageBuffer<Rgba<u8>, _> = ImageBuffer::from_raw(width, height, processed_pixels)
        .ok_or_else(|| ProjectError::InvalidProject("Failed to construct image buffer".into()))?;

    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)?;
    Ok(png_bytes)
}

/// Exports raw RGBA8 pixels directly to a PNG file on disk.
pub fn export_canvas_to_png_file<P: AsRef<Path>>(
    path: P,
    rgba_pixels: &[u8],
    width: u32,
    height: u32,
    options: &ImageExportOptions,
) -> Result<(), ProjectError> {
    let png_bytes = export_canvas_to_png(rgba_pixels, width, height, options)?;
    let mut file = File::create(path)?;
    file.write_all(&png_bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_export_canvas_to_png() {
        let width = 2;
        let height = 2;
        // Semi-transparent red pixel
        let rgba = vec![
            255, 0, 0, 128,
            0, 255, 0, 255,
            0, 0, 255, 64,
            0, 0, 0, 0,
        ];

        // 1. Transparent export
        let transparent_png = export_canvas_to_png(
            &rgba,
            width,
            height,
            &ImageExportOptions::default(),
        )
        .expect("Transparent PNG export should succeed");

        assert_eq!(&transparent_png[0..8], b"\x89PNG\r\n\x1a\n");

        // 2. White background compositing
        let white_bg_opts = ImageExportOptions {
            background_color: Some([255, 255, 255, 255]),
        };
        let opaque_png = export_canvas_to_png(
            &rgba,
            width,
            height,
            &white_bg_opts,
        )
        .expect("Opaque PNG export should succeed");

        assert_eq!(&opaque_png[0..8], b"\x89PNG\r\n\x1a\n");

        // Decode and check pixel at (0, 0)
        let decoded = image::load_from_memory(&opaque_png).unwrap().to_rgba8();
        let p = decoded.get_pixel(0, 0);
        // Red blended over white: roughly 255, 127, 127, 255
        assert!(p[0] >= 250);
        assert!(p[1] >= 120 && p[1] <= 135);
        assert!(p[2] >= 120 && p[2] <= 135);
        assert_eq!(p[3], 255);
    }
}
