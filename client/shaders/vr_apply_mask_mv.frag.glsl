#version 450

#extension GL_EXT_multiview : require

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 out_color;

// Mask-only apply: merged contributor alpha (NEAREST — the feather
// bands are already filtered) straight into the submit image, no
// verdict tap. Used when no virtual-depth frame paired (toggle off,
// decoder dead, transition frames): the verdict would clear to 1 and
// multiply by 1, so skipping the whole verdict pass + barrier and
// copying merged directly is pixel-identical with one tap instead of
// two. RGB stays zero (downstream the REPLACE blend preserves dst
// color, same as the verdict apply it replaces).
//
// Only binding 0 is declared: the pipeline shares the 2-binding
// apply layout (binding 1 is simply never written or sampled here).
layout(set = 0, binding = 0) uniform sampler2DArray merged_tex;

void main()
{
	vec3 buv = vec3(uv, float(gl_ViewIndex));
	float a = texture(merged_tex, buv).a;
	out_color = vec4(0.0, 0.0, 0.0, a);
}
