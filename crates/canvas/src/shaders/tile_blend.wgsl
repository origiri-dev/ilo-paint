// Shader-based linear premultiplied layer blending for 256x256 Rgba16Float tiles.
// Composites `t_src` (optionally modified by `t_scratch`) onto `t_dst` using
// mathematically exact Porter-Duff & W3C separable blend formulas.

struct TileBlendUniforms {
    opacity: f32,
    blend_mode: u32,
    scratch_mode: u32, // 0 = none, 1 = normal (Source-Over), 2 = erase (Destination-Out)
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u_blend: TileBlendUniforms;
@group(0) @binding(1) var t_dst: texture_2d<f32>;
@group(0) @binding(2) var t_src: texture_2d<f32>;
@group(0) @binding(3) var t_scratch: texture_2d<f32>;
@group(0) @binding(4) var s_tile: sampler;

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let uv = uvs[vid];
    var out: VertexOutput;
    out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

fn overlay_channel(d: f32, s: f32) -> f32 {
    if (d <= 0.5) {
        return 2.0 * d * s;
    }
    return 1.0 - 2.0 * (1.0 - d) * (1.0 - s);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let dst = textureSample(t_dst, s_tile, in.uv);
    var src = textureSample(t_src, s_tile, in.uv);

    if (u_blend.scratch_mode == 1u) {
        let sc = textureSample(t_scratch, s_tile, in.uv);
        src = sc + src * (1.0 - clamp(sc.a, 0.0, 1.0));
    } else if (u_blend.scratch_mode == 2u) {
        let sc = textureSample(t_scratch, s_tile, in.uv);
        src = src * (1.0 - clamp(sc.a, 0.0, 1.0));
    }

    // Premultiplied opacity scaling
    src = src * u_blend.opacity;
    let sa = clamp(src.a, 0.0, 1.0);
    if (sa <= 1e-6) {
        return dst;
    }

    let da = clamp(dst.a, 0.0, 1.0);
    let out_a = sa + da * (1.0 - sa);

    // 0: Normal (Source-Over)
    if (u_blend.blend_mode == 0u) {
        return vec4<f32>(src.rgb + dst.rgb * (1.0 - sa), out_a);
    }

    // 3: Add (Linear Dodge)
    if (u_blend.blend_mode == 3u) {
        return vec4<f32>(src.rgb + dst.rgb, clamp(out_a, 0.0, 1.0));
    }

    // Separable blend modes using W3C premultiplied composition:
    // C_out = (1 - da) * Cs_premul + (1 - sa) * Cd_premul + sa * da * B(Cd, Cs)
    let src_c = src.rgb / max(sa, 1e-5);
    let dst_c = dst.rgb / max(da, 1e-5);

    var blended = src_c;
    if (u_blend.blend_mode == 1u) {
        // 1: Multiply
        blended = dst_c * src_c;
    } else if (u_blend.blend_mode == 2u) {
        // 2: Screen
        blended = dst_c + src_c - dst_c * src_c;
    } else if (u_blend.blend_mode == 4u) {
        // 4: Overlay
        blended = vec3<f32>(
            overlay_channel(dst_c.r, src_c.r),
            overlay_channel(dst_c.g, src_c.g),
            overlay_channel(dst_c.b, src_c.b),
        );
    }

    let out_rgb = (1.0 - da) * src.rgb + (1.0 - sa) * dst.rgb + (sa * da) * blended;
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), out_a);
}
