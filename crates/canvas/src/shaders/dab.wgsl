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
    @location(5) inst_tip_mode: f32,
    @location(6) inst_aspect_ratio: f32,
    @location(7) inst_grain_scale: f32,
    @location(8) inst_grain_depth: f32,
    @location(9) inst_wet_edge: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) hardness: f32,
    @location(3) @interpolate(flat) tip_mode: f32,
    @location(4) @interpolate(flat) aspect_ratio: f32,
    @location(5) @interpolate(flat) grain_scale: f32,
    @location(6) world_pixel: vec2<f32>,
    @location(7) @interpolate(flat) grain_depth: f32,
    @location(8) @interpolate(flat) wet_edge: f32,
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

    // Scale uv by aspect ratio
    let aspect = max(in.inst_aspect_ratio, 0.2);
    let local_pt = vec2<f32>(uv.x * aspect, uv.y);

    let cos_r = cos(in.inst_rotation);
    let sin_r = sin(in.inst_rotation);
    let rotated = vec2<f32>(
        local_pt.x * cos_r - local_pt.y * sin_r,
        local_pt.x * sin_r + local_pt.y * cos_r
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
    out.tip_mode = in.inst_tip_mode;
    out.aspect_ratio = aspect;
    out.grain_scale = in.inst_grain_scale;
    out.world_pixel = pixel_pos;
    out.grain_depth = in.inst_grain_depth;
    out.wet_edge = in.inst_wet_edge;
    return out;
}

// Multi-octave pseudo-random noise function for procedural paper grain & tooth
fn hash2(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    let dot_val = dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * dot_val);
}

fn paper_tooth(coord: vec2<f32>, scale: f32) -> f32 {
    let p = coord * scale;
    let n1 = hash2(floor(p));
    let n2 = hash2(floor(p * 2.13 + vec2<f32>(17.1, 31.7)));
    let n3 = hash2(floor(p * 4.37 + vec2<f32>(53.3, 11.9)));
    return n1 * 0.5 + n2 * 0.35 + n3 * 0.15;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let dist = length(in.uv);
    if (dist > 1.0) {
        discard;
    }

    var alpha = 1.0;

    // tip_mode:
    // 0.0 = Round SDF / Continuous Hardness
    // 1.0 = Pencil Grain / Tooth
    // 2.0 = Soft Gaussian Airbrush
    // 3.0 = Calligraphy Flat
    if (in.tip_mode > 1.5 && in.tip_mode < 2.5) {
        // Soft Gaussian Airbrush: smooth exponential falloff
        alpha = exp(-3.0 * dist * dist);
    } else {
        // Continuous hardness falloff curve
        let edge = clamp(in.hardness * 0.999, 0.0, 0.999);
        alpha = 1.0 - smoothstep(edge, 1.0, dist);
    }

    // Watercolor wet-edge fringing:
    // Pigment concentrates at the outer perimeter of the dab due to capillary drying
    if (in.wet_edge > 0.01) {
        let edge_factor = pow(dist, 2.5);
        let fringe = 1.0 + in.wet_edge * 2.2 * edge_factor;
        alpha *= fringe;
    }

    // Procedural paper grain / tooth modulation:
    // When grain_depth > 0 or in Pencil mode, canvas world coordinates modulate density
    if (in.grain_depth > 0.01 || (in.tip_mode > 0.5 && in.tip_mode < 1.5)) {
        let depth = max(in.grain_depth, select(0.0, 0.65, in.tip_mode > 0.5 && in.tip_mode < 1.5));
        let tooth = paper_tooth(in.world_pixel, in.grain_scale * 0.25);
        let grain_mod = smoothstep(0.1, 0.9, tooth);
        let modulation = mix(1.0, grain_mod * 1.3, depth);
        alpha *= modulation;
    }

    return vec4<f32>(in.color.rgb, clamp(in.color.a * alpha, 0.0, 1.0));
}
