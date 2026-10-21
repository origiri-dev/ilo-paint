struct LayerUniforms {
    opacity: f32,
    blend_mode: u32,
    has_scratch: u32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> u_layer: LayerUniforms;
@group(0) @binding(1) var t_layer: texture_2d<f32>;
@group(0) @binding(2) var s_layer: sampler;
@group(0) @binding(3) var t_scratch: texture_2d<f32>;
@group(0) @binding(4) var s_scratch: sampler;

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

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    var layer_sample = textureSample(t_layer, s_layer, in.uv);

    // If scratch buffer is active on this layer, composite scratch over layer first
    if (u_layer.has_scratch != 0u) {
        let scratch_sample = textureSample(t_scratch, s_scratch, in.uv);
        let s_a = scratch_sample.a;
        let l_a = layer_sample.a * (1.0 - s_a);
        let out_a = s_a + l_a;
        if (out_a > 1e-4) {
            let rgb = (scratch_sample.rgb * s_a + layer_sample.rgb * l_a) / out_a;
            layer_sample = vec4<f32>(rgb, out_a);
        }
    }

    layer_sample.a *= u_layer.opacity;
    if (layer_sample.a < 1e-4) {
        discard;
    }

    return layer_sample;
}
