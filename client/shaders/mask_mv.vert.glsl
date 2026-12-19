#version 450

#extension GL_EXT_multiview : require

// Multiview silhouette vertex shader: per-eye MVP
// selected by gl_ViewIndex. One draw broadcasts to both layers, halving
// the hidden renderpass begins (8 per-eye to 4 multiview). Plain integer
// indexing only (see AGENTS.md: no mat3/ternary on this driver path).
layout(location = 0) in vec3 pos;

layout(push_constant) uniform PushConstants
{
	mat4 mvp[2];
	// First-acquisition fade: global silhouette opacity, ramps 0 -> 1.
	// Read by the fragment stage; the blur chain is linear in alpha so
	// the whole window (interior and feather band) fades uniformly.
	float opacity;
}
pc;

void main()
{
	gl_Position = pc.mvp[gl_ViewIndex] * vec4(pos, 1.0);
}
