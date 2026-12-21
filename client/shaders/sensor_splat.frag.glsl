#version 450

// Splat pass-through fragment: stores the flat quad-max planar display
// depth (meters, from the TL provoking vertex) into the transient R16F
// image. Quads with no valid in-front corner arrive as <= 0 and discard
// to honest FAR holes (no-data/behind-camera). No sampling, no UBO —
// the depth test already resolved visibility. Blending off (replace).

layout(location = 0) flat in float v_bg;

layout(location = 0) out float out_depth;

void main()
{
	if (v_bg <= 0.0)
		discard;
	out_depth = v_bg;
}
