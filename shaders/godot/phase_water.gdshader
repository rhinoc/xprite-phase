shader_type canvas_item;
// Universal Shoreline SDF Water Freeze / Transformation Shader for Godot 4 (@xprite/phase)
// phase_map channels:
//   R = normalized shore distance rank (0..240)
//   G = water/ice tone index (0..4)
//   B = bit 3 (8): glare streak | bits 0..2: surface drift stage (1..3)
//   A = 255 open water, 200..250 branching fracture filament progression

uniform float front_progress = 0.0;   // 0 = open water, 1 = fully frozen/transformed
uniform int drift_stage = 0;          // 0..3 snow/petal drift stage on frozen surface
uniform bool synchronized_wavefront = false; // true for SynchronizedWavefront (R stores arrival rank in 0..254)
uniform vec3 water_ramp[5];
uniform vec3 rim_color = vec3(0.95, 0.98, 1.0);

bool is_open(sampler2D map, vec2 uv, float front_rank) {
	vec4 s = texture(map, uv);
	return s.a > 0.0 && round(s.r * 255.0) >= front_rank;
}

void fragment() {
	vec4 m = texture(TEXTURE, UV);
	float rank = round(m.r * 255.0);
	float front_rank = front_progress * (synchronized_wavefront ? 254.0 : 245.0);
	if (m.a == 0.0 || rank >= front_rank) {
		COLOR = vec4(0.0);
	} else {
		int tone = clamp(int(round(m.g * 255.0)), 0, 4);
		int flags = int(round(m.b * 255.0));
		int alpha = int(round(m.a * 255.0));
		vec3 col = water_ramp[tone];
		vec3 up = water_ramp[min(4, tone + 1)];
		vec2 px = TEXTURE_PIXEL_SIZE;
		if (front_progress < 0.97 && rank > 8.0 && (
			is_open(TEXTURE, UV + vec2(px.x, 0.0), front_rank) ||
			is_open(TEXTURE, UV - vec2(px.x, 0.0), front_rank) ||
			is_open(TEXTURE, UV + vec2(0.0, px.y), front_rank) ||
			is_open(TEXTURE, UV - vec2(0.0, px.y), front_rank)
		)) {
			col = rim_color;
		} else {
			if ((flags & 8) != 0) col = up;
			if (alpha < 255 && (front_progress - 0.65) / 0.35 >= float(alpha - 200) / 50.0) {
				col = water_ramp[1];
			}
			int ss = flags & 7;
			if (ss > 0 && ss <= drift_stage) col = up;
		}
		COLOR = vec4(col, 1.0);
	}
}
