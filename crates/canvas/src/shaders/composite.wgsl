struct CompositeUniforms {
    canvas_size: vec2<f32>,
    viewport_size: vec2<f32>,
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> u_comp: CompositeUniforms;

@group(0) @binding(1)
var t_composite: texture_2d<f32>;
@group(0) @binding(2)
var s_composite: sampler;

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

    let comp_sample = textureSample(t_composite, s_composite, in.uv);

    // Alpha blend canvas composite over checkerboard
    let final_rgb = mix(bg_color.rgb, comp_sample.rgb, comp_sample.a);
    return vec4<f32>(final_rgb, 1.0);
}
