struct CompositeUniforms {
    canvas_size: vec2<f32>,
    viewport_size: vec2<f32>,
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> u_comp: CompositeUniforms;

@group(0) @binding(1)
var t_layer: texture_2d<f32>;
@group(0) @binding(2)
var s_layer: sampler;

@group(0) @binding(3)
var t_scratch: texture_2d<f32>;
@group(0) @binding(4)
var s_scratch: sampler;

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
    var canvas_corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
    let uv = canvas_corners[vid];
    let canvas_pixel = uv * u_comp.canvas_size;

    let clip = u_comp.view_proj * vec4<f32>(canvas_pixel, 0.0, 1.0);

    var out: VertexOutput;
    out.clip_pos = clip;
    out.uv = uv;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Checkerboard pattern for transparent canvas background
    let check_size = 16.0;
    let pixel = in.uv * u_comp.canvas_size;
    let check = (floor(pixel.x / check_size) + floor(pixel.y / check_size)) % 2.0;
    let bg_color = select(vec4<f32>(0.92, 0.92, 0.92, 1.0), vec4<f32>(1.0, 1.0, 1.0, 1.0), check == 0.0);

    let layer_sample = textureSample(t_layer, s_layer, in.uv);
    let scratch_sample = textureSample(t_scratch, s_scratch, in.uv);

    // Normal blend: scratch over layer
    let s_alpha = scratch_sample.a;
    let l_alpha = layer_sample.a * (1.0 - s_alpha);
    let out_alpha = s_alpha + l_alpha;

    var rgb = vec3<f32>(0.0);
    if (out_alpha > 1e-4) {
        rgb = (scratch_sample.rgb * s_alpha + layer_sample.rgb * l_alpha) / out_alpha;
    }

    // Blend over checkerboard
    let final_rgb = mix(bg_color.rgb, rgb, out_alpha);
    return vec4<f32>(final_rgb, 1.0);
}
