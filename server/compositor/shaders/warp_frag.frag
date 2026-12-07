/*
 * WiVRn VR streaming
 * Copyright (C) 2026  Patrick Nicolas <patricknicolas@laposte.net>
 *
 * Baseline full-res mesh warp, fragment stage: bilinear sample of the
 * source color at the interpolated UV. No tables, no box gather, no
 * YCbCr conversion here — the existing foveation compute reads this
 * pass's scratch output and does all of that unchanged.
 */

#version 450

layout(set = 0, binding = 1) uniform sampler2D src_color;

layout(location = 0) noperspective in vec2 src_uv;

layout(location = 0) out vec4 out_color;

void main()
{
	out_color = texture(src_color, src_uv);
}
