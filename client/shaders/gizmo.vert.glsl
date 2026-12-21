#version 450

layout(location = 0) in vec3 pos;
layout(location = 1) in vec4 color;

layout(location = 0) out vec4 vcolor;

layout(push_constant) uniform PushConstants
{
	mat4 mvp;
} pc;

void main()
{
	gl_Position = pc.mvp * vec4(pos, 1.0);
	vcolor = color;
}
