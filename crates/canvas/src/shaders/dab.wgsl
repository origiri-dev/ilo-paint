struct CanvasUniforms {
    canvas_size: vec2<f32>,
    _padding: vec2<f32>,
};

@group(0) @binding(0)
var<uniform> u_canvas: CanvasUniforms;

struct VertexInput {
    @builtin(vertex_index) vertex_index: u32,
    // Instance attributes
    @location(0) inst_pos: vec2<f32>,
    @location(1) inst_radius: f32,
    @location(2) inst_hardness: f32,
    @location(3) inst_color: vec4<f32>,
    @location(4) inst_rotation: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) hardness: f32,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var quad_uv = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
    );
    let uv = quad_uv[in.vertex_index];

    let cos_r = cos(in.inst_rotation);
    let sin_r = sin(in.inst_rotation);
    let rotated = vec2<f32>(
        uv.x * cos_r - uv.y * sin_r,
        uv.x * sin_r + uv.y * cos_r
    );

    let pixel_pos = in.inst_pos + rotated * in.inst_radius;

    // Convert pixel coordinates (0..width, 0..height, Y-down) to NDC [-1..1, -1..1, Y-up]
    let ndc_x = (pixel_pos.x / u_canvas.canvas_size.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - (pixel_pos.y / u_canvas.canvas_size.y) * 2.0;

    var out: VertexOutput;
    out.clip_position = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = uv;
    out.color = in.inst_color;
    out.hardness = in.inst_hardness;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let dist = length(in.uv);
    if (dist > 1.0) {
        discard;
    }

    let edge = in.hardness * 0.999;
    let alpha = 1.0 - smoothstep(edge, 1.0, dist);

    return vec4<f32>(in.color.rgb, in.color.a * alpha);
}
