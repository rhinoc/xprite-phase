shader_type canvas_item;
// Universal 2.5D Phase-Field Surface Shader for Godot 4 (@xprite/phase)
// phase_map channels:
//   R = continuous arrival rank (0..255)
//   G = 2.5D normal-lit tone index (0..4)
//   B = bitflags (bits 0..2: discrete stage 1..4, bit 4: lifted outline, bit 5: extruded cap, bit 6: overhang filament)

uniform sampler2D phase_map : filter_nearest;
uniform int stage = 0;                // active discrete stage (0..4)
uniform float accum_progress = -1.0;  // continuous progress in [0..1]; < 0 falls back to stage / 4.0
uniform float cool_amount = 0.0;      // seasonal palette shift (0..1)
uniform vec3 tones[5];                // 5-tone overlay palette ramp
uniform vec3 outline_color = vec3(0.13, 0.14, 0.20);
uniform vec3 overhang_color = vec3(0.75, 0.87, 0.96);

void fragment() {
	vec4 base = texture(TEXTURE, UV);
	vec4 pm = texture(phase_map, UV);
	float accumulation = accum_progress >= 0.0 ? accum_progress : float(stage) * 0.25;

	int rank_i = int(round(pm.r * 255.0));
	int flags = int(round(pm.b * 255.0));
	int st = flags & 7;
	int tone = clamp(int(round(pm.g * 255.0)), 0, 4);
	bool active_by_rank = rank_i > 0
		? (accumulation >= float(rank_i) / 254.0 && accumulation > 0.001)
		: (st > 0 && st <= stage);

	if (base.a == 0.0) {
		if ((flags & (16 | 32 | 64)) != 0 && active_by_rank) {
			vec3 ext_col = (flags & 16) != 0 ? outline_color : ((flags & 64) != 0 ? overhang_color : tones[tone]);
			COLOR = vec4(ext_col, 1.0);
		} else {
			COLOR = vec4(0.0);
		}
	} else {
		vec3 grey = vec3(dot(base.rgb, vec3(0.3, 0.59, 0.11)));
		vec3 col = mix(base.rgb, grey, 0.32 * cool_amount) * (1.0 + cool_amount * vec3(-0.11, -0.04, 0.11));
		if (st > 0 && rank_i < 255 && active_by_rank) {
			col = tones[tone];
		}
		COLOR = vec4(clamp(col, 0.0, 1.0), base.a);
	}
}
