// `immediate` is naga's WGSL spelling (since naga 30) for what Vulkan calls
// a push constant -- `origami-viewport`'s `compile_spirv` already enables
// `Capabilities::IMMEDIATES`, which is exactly what gates this address
// space, so no descriptor set/uniform buffer plumbing is needed here.
struct PushConstants {
    mvp: mat4x4<f32>,
    // `tint` multiplies the mesh's own baked vertex color -- used for the
    // editor selection highlight (see rafgra-core::Scene::renderables).
    tint: vec4<f32>,
};
var<immediate> pc: PushConstants;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec3<f32>,
    // Plumbed through for the next step (texture sampling / 2D
    // illustration painting); not read by fs_main yet.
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
    return vec4<f32>(input.color, 1.0);
}
