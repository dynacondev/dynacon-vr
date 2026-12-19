#version 450

// Fullscreen triangle, no vertex input. uv (0,0) is the top-left texel,
// matching the raster target layout (Vulkan viewport y=0,h convention).
layout(location = 0) out vec2 uv;

void main()
{
	uv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
	gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
