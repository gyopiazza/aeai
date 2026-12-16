import math, random

DSP_ARCHETYPES = {
    "subtractive_synth": {
        # Oscillators & Mixer
        "osc1_wave": {"aliases": ["OSC1_Wave", "OscA_Shape", "Wave_1", "VCO1_Waveform"], "scale": ["Sine", "Triangle", "Saw", "Square"], "unit": "enum", "curve": "stepped"},
        "osc2_wave": {"aliases": ["OSC2_Wave", "OscB_Shape", "Wave_2", "VCO2_Waveform"], "scale": ["Sine", "Triangle", "Saw", "Square"], "unit": "enum", "curve": "stepped"},
        "osc2_semi": {"aliases": ["OSC2_Semi", "OscB_Pitch", "Coarse_2", "VCO2_Tune"], "scale": (-24.0, 24.0), "unit": "st", "curve": "linear"},
        "osc_mix": {"aliases": ["Osc_Mix", "Osc1_Osc2_Bal", "VCO_Balance", "Mix_AB"], "scale": (0.0, 100.0), "unit": "%", "curve": "linear"},
        "unison_detune": {"aliases": ["Unison_Detune", "Osc_Spread", "Detune_Amt", "Fatness"], "scale": (0.0, 100.0), "unit": "%", "curve": "linear"},
        "noise_level": {"aliases": ["Noise_Level", "Noise_Vol", "Sub_Noise", "White_Noise"], "scale": (0.0, 100.0), "unit": "%", "curve": "linear"},
        "glide": {"aliases": ["Glide", "Portamento", "Glide_Time", "Porta_ms"], "scale": (0.0, 1000.0), "unit": "ms", "curve": "exp"},
        # Filter & Routing
        "filter_type": {"aliases": ["Filter_Type", "VCF_Mode", "F1_Type", "Filter_Mode"], "scale": ["LPF", "BPF", "HPF"], "unit": "enum", "curve": "stepped"},
        "filter_slope": {"aliases": ["Filter_Slope", "VCF_Poles", "dB_Oct", "F1_Slope"], "scale": ["12dB", "24dB"], "unit": "enum", "curve": "stepped"},
        "cutoff": {"aliases": ["Cutoff", "VCF1_Freq", "LPF_Hz", "F1_Cut", "Filter_Freq"], "scale": (20.0, 20000.0), "unit": "Hz", "curve": "log"},
        "resonance": {"aliases": ["Resonance", "VCF1_Res", "Q_Factor", "Emphasis"], "scale": (0.0, 100.0), "unit": "%", "curve": "linear"},
        "filter_env_amt": {"aliases": ["F_Env_Amt", "VCF_Mod", "Env2_To_Cutoff", "Filter_Env_Depth"], "scale": (-100.0, 100.0), "unit": "%", "curve": "linear"},
        # Envelopes (Amp & Filter)
        "amp_attack": {"aliases": ["Amp_Attack", "Env1_Att", "VCA_Attack", "A_Time"], "scale": (0.0, 5000.0), "unit": "ms", "curve": "exp"},
        "amp_decay": {"aliases": ["Amp_Decay", "Env1_Dec", "VCA_Decay", "D_Time"], "scale": (1.0, 5000.0), "unit": "ms", "curve": "exp"},
        "amp_sustain": {"aliases": ["Amp_Sustain", "Env1_Sus", "VCA_Sus", "S_Level"], "scale": (0.0, 100.0), "unit": "%", "curve": "linear"},
        "amp_release": {"aliases": ["Amp_Release", "Env1_Rel", "VCA_Rel", "R_Time"], "scale": (1.0, 8000.0), "unit": "ms", "curve": "exp"},
        "filter_attack": {"aliases": ["F_Env_Attack", "Env2_Att", "VCF_Attack"], "scale": (0.0, 5000.0), "unit": "ms", "curve": "exp"},
        "filter_decay": {"aliases": ["F_Env_Decay", "Env2_Dec", "VCF_Decay", "Filter_Dec"], "scale": (1.0, 5000.0), "unit": "ms", "curve": "exp"},
        "filter_sustain": {"aliases": ["F_Env_Sus", "Env2_Sus", "VCF_Sustain"], "scale": (0.0, 100.0), "unit": "%", "curve": "linear"},
        # LFO
        "lfo1_wave": {"aliases": ["LFO1_Wave", "Mod1_Shape", "LFO_Waveform"], "scale": ["Sine", "Triangle", "Saw", "Square", "S&H"], "unit": "enum", "curve": "stepped"},
        "lfo1_rate": {"aliases": ["LFO1_Rate", "Mod1_Freq", "LFO_Speed", "Vib_Rate"], "scale": (0.1, 20.0), "unit": "Hz", "curve": "log"},
        "lfo1_depth": {"aliases": ["LFO1_Depth", "Mod1_Amt", "LFO_Pitch_Amt", "Mod_Depth"], "scale": (0.0, 100.0), "unit": "%", "curve": "linear"},
    },

    "parametric_eq": {
        "hpf_active": {"aliases": ["HPF_On", "Band1_Active", "LowCut_Enable", "B1_Bypass"], "scale": ["Off", "On"], "unit": "enum", "curve": "stepped"},
        "hpf_freq": {"aliases": ["HPF_Freq", "Low_Cut", "Band1_Freq", "Sub_Cut_Hz"], "scale": (20.0, 500.0), "unit": "Hz", "curve": "log"},
        "low_shelf_freq": {"aliases": ["Low_Shelf_Hz", "LS_Freq", "Band2_Freq", "Bass_Hz"], "scale": (40.0, 400.0), "unit": "Hz", "curve": "log"},
        "low_shelf_gain": {"aliases": ["Low_Shelf_dB", "LS_Gain", "Band2_Gain", "Bass_dB"], "scale": (-15.0, 15.0), "unit": "dB", "curve": "linear"},
        "low_mid_freq": {"aliases": ["Band3_Freq", "LM_Freq", "Bell1_Hz", "Mud_Freq"], "scale": (120.0, 1200.0), "unit": "Hz", "curve": "log"},
        "low_mid_gain": {"aliases": ["Band3_Gain", "LM_Gain", "Bell1_dB", "Mud_Gain"], "scale": (-15.0, 15.0), "unit": "dB", "curve": "linear"},
        "low_mid_q": {"aliases": ["Band3_Q", "LM_Q", "Bell1_Bandwidth", "Q_3"], "scale": (0.2, 12.0), "unit": "Q", "curve": "log"},
        "high_mid_freq": {"aliases": ["Band4_Freq", "HM_Freq", "Presence_Hz", "Bell2_Hz"], "scale": (1000.0, 8000.0), "unit": "Hz", "curve": "log"},
        "high_mid_gain": {"aliases": ["Band4_Gain", "HM_Gain", "Presence_dB", "Bell2_dB"], "scale": (-15.0, 15.0), "unit": "dB", "curve": "linear"},
        "high_mid_q": {"aliases": ["Band4_Q", "HM_Q", "Bell2_Bandwidth", "Q_4"], "scale": (0.2, 12.0), "unit": "Q", "curve": "log"},
        "high_shelf_freq": {"aliases": ["High_Shelf_Hz", "HS_Freq", "Air_Freq", "Band5_Freq"], "scale": (4000.0, 16000.0), "unit": "Hz", "curve": "log"},
        "high_shelf_gain": {"aliases": ["High_Shelf_dB", "HS_Gain", "Air_Gain", "Band5_Gain"], "scale": (-15.0, 15.0), "unit": "dB", "curve": "linear"},
        "lpf_freq": {"aliases": ["LPF_Freq", "High_Cut", "Band6_Freq", "Top_Cut_Hz"], "scale": (2000.0, 20000.0), "unit": "Hz", "curve": "log"},
    },

    "compressor": {
        "threshold": {"aliases": ["Threshold", "Thresh", "T_dB", "Comp_Thresh"], "scale": (-60.0, 0.0), "unit": "dB", "curve": "linear"},
        "ratio": {"aliases": ["Ratio", "Comp_Ratio", "Compression", "R_Val"], "scale": (1.0, 20.0), "unit": ":1", "curve": "exp"},
        "attack": {"aliases": ["Attack", "Att_ms", "Time_In", "Env_Attack"], "scale": (0.1, 200.0), "unit": "ms", "curve": "exp"},
        "release": {"aliases": ["Release", "Rel_ms", "Recovery", "Env_Release"], "scale": (10.0, 2000.0), "unit": "ms", "curve": "exp"},
        "knee": {"aliases": ["Knee", "Knee_dB", "Soft_Knee", "Curve_Knee"], "scale": (0.0, 24.0), "unit": "dB", "curve": "linear"},
        "sc_hpf": {"aliases": ["SC_Filter", "Key_HPF", "Sidechain_LowCut", "SC_Hz"], "scale": (20.0, 500.0), "unit": "Hz", "curve": "log"},
        "makeup": {"aliases": ["Makeup_Gain", "Out_Gain", "Makeup_dB", "Post_Gain"], "scale": (0.0, 24.0), "unit": "dB", "curve": "linear"},
        "mix": {"aliases": ["Dry_Wet", "Parallel_Mix", "Blend", "Mix_Pct"], "scale": (0.0, 100.0), "unit": "%", "curve": "linear"},
    },

    "reverb": {
        "decay_time": {"aliases": ["Decay", "RT60", "Reverb_Time", "Tail_Sec"], "scale": (0.2, 15.0), "unit": "s", "curve": "exp"},
        "predelay": {"aliases": ["Pre_Delay", "PreDelay_ms", "Initial_Delay"], "scale": (0.0, 250.0), "unit": "ms", "curve": "linear"},
        "room_size": {"aliases": ["Size", "Room_Size", "Space_Scale", "Diffusion_Size"], "scale": (0.0, 100.0), "unit": "%", "curve": "linear"},
        "damping": {"aliases": ["High_Damp", "HF_RollOff", "Damping", "Tone_Damp"], "scale": (1000.0, 20000.0), "unit": "Hz", "curve": "log"},
        "low_cut": {"aliases": ["Low_Cut", "HPF_Hz", "Bass_Cut", "Mud_Filter"], "scale": (20.0, 600.0), "unit": "Hz", "curve": "log"},
        "mix": {"aliases": ["Dry_Wet", "Mix", "Reverb_Level", "Wet_Pct"], "scale": (0.0, 100.0), "unit": "%", "curve": "linear"},
    },

    "delay": {
        "sync_mode": {"aliases": ["Sync", "Tempo_Sync", "Beat_Lock"], "scale": ["Free_ms", "Tempo_Sync"], "unit": "enum", "curve": "stepped"},
        "delay_time": {"aliases": ["Time_ms", "Delay_Time", "L_Delay_ms"], "scale": (1.0, 2000.0), "unit": "ms", "curve": "exp"},
        "sync_div": {"aliases": ["Sync_Rate", "Note_Div", "Beat_Division"], "scale": ["1/16", "1/8", "1/8D", "1/4", "1/4D", "1/2"], "unit": "enum", "curve": "stepped"},
        "feedback": {"aliases": ["Feedback", "Regen", "Repeats", "FB_Pct"], "scale": (0.0, 100.0), "unit": "%", "curve": "linear"},
        "filter_cutoff": {"aliases": ["Tone", "LPF_Hz", "Damp", "Feedback_LPF"], "scale": (400.0, 20000.0), "unit": "Hz", "curve": "log"},
        "ping_pong": {"aliases": ["Ping_Pong", "Stereo_Mode", "Cross_Feed"], "scale": ["Off", "On"], "unit": "enum", "curve": "stepped"},
        "mix": {"aliases": ["Dry_Wet", "Mix", "Echo_Level", "Wet_Pct"], "scale": (0.0, 100.0), "unit": "%", "curve": "linear"},
    },

    "saturator": {
        "drive": {"aliases": ["Drive", "Input_Gain", "Sat_Amt", "Warmth"], "scale": (0.0, 36.0), "unit": "dB", "curve": "linear"},
        "curve_type": {"aliases": ["Mode", "Color", "Sat_Type", "Algorithm"], "scale": ["Tape", "Tube", "SoftClip", "HardClip"], "unit": "enum", "curve": "stepped"},
        "tone": {"aliases": ["Tilt", "Color_Freq", "Tone_Filter", "Pre_Emphasis"], "scale": (-100.0, 100.0), "unit": "%", "curve": "linear"},
        "output_gain": {"aliases": ["Out_Trim", "Ceiling", "Output_dB", "Post_Level"], "scale": (-24.0, 12.0), "unit": "dB", "curve": "linear"},
        "mix": {"aliases": ["Dry_Wet", "Mix", "Parallel_Sat"], "scale": (0.0, 100.0), "unit": "%", "curve": "linear"},
    },

    "limiter": {
        "threshold": {"aliases": ["Threshold", "Input_Gain", "Drive_dB", "Limit_Thresh"], "scale": (-24.0, 0.0), "unit": "dB", "curve": "linear"},
        "ceiling": {"aliases": ["Ceiling", "Out_Ceiling", "Max_Peak", "True_Peak_Max"], "scale": (-6.0, 0.0), "unit": "dB", "curve": "linear"},
        "release": {"aliases": ["Release", "Rel_ms", "Recovery_Time"], "scale": (5.0, 500.0), "unit": "ms", "curve": "exp"},
    }
}

def format_display_value(norm_val, spec):
    curve = spec["curve"]
    scale = spec["scale"]
    unit = spec["unit"]

    if curve == "stepped":
        n = len(scale)
        idx = min(int(norm_val * n), n - 1)
        stops = ", ".join(f"{round(i/(n-1) if n>1 else 0, 2)}:{lbl}" for i, lbl in enumerate(scale))
        return scale[idx], f"Enum [{stops}]"

    lo, hi = scale
    if curve == "linear":
        phys = lo + norm_val * (hi - lo)
    elif curve == "log":
        phys = lo * ((hi / lo) ** norm_val)
    elif curve == "exp":
        phys = lo + (norm_val ** 2.0) * (hi - lo)

    return f"{round(phys, 1)} {unit}", f"{lo}{unit} to {hi}{unit} ({curve})"


def build_realistic_mock_device(archetype_name):
    concepts = DSP_ARCHETYPES[archetype_name]
    params = {}

    for concept_key, spec in concepts.items():
        # Randomly omit ~15% of optional controls so the model checks what exists
        if random.random() < 0.15:
            continue
        param_name = random.choice(spec["aliases"])
        norm_val = round(random.uniform(0.05, 0.85), 2)
        display_str, range_str = format_display_value(norm_val, spec)

        params[param_name] = {
            "value": norm_val,
            "display": display_str,
            "range": range_str
        }

    # Add 4–6 unrelated distractor controls
    distractors = ["GUI_Scale", "Macro_1", "Macro_2", "Voice_Pan", "Output_Trim", "Bypass_All"]
    for d in random.sample(distractors, k=random.randint(4, 6)):
        val = round(random.uniform(0.0, 1.0), 2)
        params[d] = {"value": val, "display": f"{int(val*100)} %", "range": "0% to 100% (linear)"}

    return params
