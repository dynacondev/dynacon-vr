#version 450

// Multiview silhouette fragment: flat silhouette (opacity
// replicated to all channels), push block widened to the multiview pair
// so the shared 132B layout reads opacity at the right offset (a
// mismatched single-MVP block here would read mvp[1][0][0] as alpha —
// orientation-dependent garbage through the DST_ALPHA blend).
layout(push_constant) uniform PushConstants
{
	mat4 mvp[2];
	float opacity;
}
pc;

layout(location = 0) out vec4 out_color;

void main()
{
	out_color = vec4(pc.opacity);
}
