// `immediate` is naga's WGSL spelling (since naga 30) for what Vulkan calls
// a push constant -- `origiri-viewport`'s `compile_spirv` already enables
// `Capabilities::IMMEDIATES`, which is exactly what gates this address
// space, so no descriptor set/uniform buffer plumbing is needed here.
struct PushConstants {
    mvp: mat4x4<f32>,
    // `tint` multiplies the mesh's own baked vertex color -- used for the
    // editor selection highlight (see rafgra-core::Scene::renderables).
    tint: vec4<f32>,
};
var<immediate> pc: PushConstants;

// WGSL has no combined-image-sampler syntax, so this is two separate
// bindings on the Vulkan side (SAMPLED_IMAGE at 0, SAMPLER at 1), not one
// COMBINED_IMAGE_SAMPLER descriptor. One shared placeholder texture for
// every draw right now -- per-material textures are a follow-up.
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.position = pc.mvp * vec4<f32>(input.position, 1.0);
    out.color = input.color * pc.tint.rgb;
    out.uv = input.uv;
    return out;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let tex_color = textureSample(tex, samp, input.uv);
    return vec4<f32>(input.color * tex_color.rgb, 1.0);
}
