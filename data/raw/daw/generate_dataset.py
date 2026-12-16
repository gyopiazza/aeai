"""Offline verified DAW episodes.

Plans name a concept and a physical target. aeai.dsp owns the curves.
A line is written only after the verifier accepts it. The default path
does not call a model.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from aeai.dsp import (
    DSP_ARCHETYPES,
    build_device,
    change_for,
    clamp,
    find_concept,
    norm_to_physical,
    physical_to_norm,
    surface_params,
)

HERE = Path(__file__).resolve().parent
SEED_FILE = HERE / "seed_prompts.json"
STATE_FILE = HERE / "progress_state.json"
OUTPUT_FILE = HERE / "daw_mcp_train.jsonl"

DRUMS = {"kick": 36, "snare": 38, "clap": 39, "closed_hat": 42, "open_hat": 46}
ROOTS = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "Eb": 3, "E": 4, "F": 5,
    "F#": 6, "Gb": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11,
}
SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
}
CHORDS = {"minor": (0, 3, 7), "major": (0, 4, 7)}
CUES = {
    1: ("open", "raise", "boost", "lengthen", "brighten", "brighter"),
    -1: ("close", "lower", "cut", "shorten", "darken", "drop"),
}
PRETTY = {
    ("subtractive_synth", "osc1_wave"): "oscillator 1 wave",
    ("subtractive_synth", "osc2_wave"): "oscillator 2 wave",
    ("subtractive_synth", "osc2_semi"): "oscillator 2 tune",
    ("subtractive_synth", "osc_mix"): "oscillator mix",
    ("subtractive_synth", "unison_detune"): "unison detune",
    ("subtractive_synth", "noise_level"): "noise level",
    ("subtractive_synth", "glide"): "glide time",
    ("subtractive_synth", "filter_type"): "filter type",
    ("subtractive_synth", "filter_slope"): "filter slope",
    ("subtractive_synth", "cutoff"): "cutoff",
    ("subtractive_synth", "resonance"): "resonance",
    ("subtractive_synth", "filter_env_amt"): "filter envelope amount",
    ("subtractive_synth", "amp_attack"): "amp attack",
    ("subtractive_synth", "amp_decay"): "amp decay",
    ("subtractive_synth", "amp_sustain"): "amp sustain",
    ("subtractive_synth", "amp_release"): "amp release",
    ("subtractive_synth", "filter_attack"): "filter attack",
    ("subtractive_synth", "filter_decay"): "filter decay",
    ("subtractive_synth", "filter_sustain"): "filter sustain",
    ("subtractive_synth", "lfo1_wave"): "LFO wave",
    ("subtractive_synth", "lfo1_rate"): "LFO rate",
    ("subtractive_synth", "lfo1_depth"): "LFO depth",
    ("parametric_eq", "hpf_active"): "high-pass enable",
    ("parametric_eq", "hpf_freq"): "high-pass frequency",
    ("parametric_eq", "low_shelf_freq"): "low-shelf frequency",
    ("parametric_eq", "low_shelf_gain"): "low-shelf gain",
    ("parametric_eq", "low_mid_freq"): "low-mid frequency",
    ("parametric_eq", "low_mid_gain"): "low-mid gain",
    ("parametric_eq", "low_mid_q"): "low-mid Q",
    ("parametric_eq", "high_mid_freq"): "high-mid frequency",
    ("parametric_eq", "high_mid_gain"): "high-mid gain",
    ("parametric_eq", "high_mid_q"): "high-mid Q",
    ("parametric_eq", "high_shelf_freq"): "high-shelf frequency",
    ("parametric_eq", "high_shelf_gain"): "high-shelf gain",
    ("parametric_eq", "lpf_freq"): "low-pass frequency",
    ("compressor", "threshold"): "compressor threshold",
    ("compressor", "ratio"): "ratio",
    ("compressor", "attack"): "compressor attack",
    ("compressor", "release"): "compressor release",
    ("compressor", "knee"): "compressor knee",
    ("compressor", "sc_hpf"): "sidechain high-pass",
    ("compressor", "makeup"): "makeup gain",
    ("compressor", "mix"): "compressor mix",
    ("reverb", "decay_time"): "reverb decay",
    ("reverb", "predelay"): "pre-delay",
    ("reverb", "room_size"): "room size",
    ("reverb", "damping"): "reverb damping",
    ("reverb", "low_cut"): "reverb bass trim",
    ("reverb", "mix"): "reverb mix",
    ("delay", "sync_mode"): "delay sync",
    ("delay", "delay_time"): "delay time",
    ("delay", "sync_div"): "delay division",
    ("delay", "feedback"): "delay feedback",
    ("delay", "filter_cutoff"): "delay cutoff",
    ("delay", "ping_pong"): "ping-pong",
    ("delay", "mix"): "delay mix",
    ("saturator", "drive"): "drive",
    ("saturator", "curve_type"): "saturation mode",
    ("saturator", "tone"): "saturation tone",
    ("saturator", "output_gain"): "saturator output",
    ("saturator", "mix"): "saturation mix",
    ("limiter", "threshold"): "limiter threshold",
    ("limiter", "ceiling"): "limiter ceiling",
    ("limiter", "release"): "limiter release",
}

SINGLES = {
    "subtractive_synth": {
        "osc1_wave": ["Sine", "Triangle", "Saw", "Square"],
        "osc2_wave": ["Sine", "Triangle", "Saw", "Square"],
        "osc2_semi": [-12, -7, 5, 12],
        "osc_mix": [20, 50, 75],
        "unison_detune": [12, 28, 45],
        "noise_level": [8, 25, 50],
        "glide": [40, 120, 300],
        "filter_type": ["LPF", "BPF", "HPF"],
        "filter_slope": ["12dB", "24dB"],
        "cutoff": [150, 400, 800, 1500, 3200, 6400],
        "resonance": [12, 28, 45, 70],
        "filter_env_amt": [-40, 15, 40],
        "amp_attack": [5, 40, 200, 900],
        "amp_decay": [90, 220, 700],
        "amp_sustain": [0, 35, 80],
        "amp_release": [60, 180, 600, 2400],
        "filter_attack": [10, 80, 300],
        "filter_decay": [80, 250, 900],
        "filter_sustain": [15, 45, 70],
        "lfo1_wave": ["Sine", "Triangle", "Saw", "Square", "S&H"],
        "lfo1_rate": [0.25, 1.5, 4, 8],
        "lfo1_depth": [10, 25, 50],
    },
    "parametric_eq": {
        "hpf_active": ["Off", "On"],
        "hpf_freq": [40, 80, 120, 200],
        "low_shelf_freq": [80, 120, 180],
        "low_shelf_gain": [-4, -2, 2, 4],
        "low_mid_freq": [200, 300, 500],
        "low_mid_gain": [-5, -3, 2, 3],
        "low_mid_q": [0.7, 1.4, 4],
        "high_mid_freq": [2000, 3500, 5000],
        "high_mid_gain": [-3, -1.5, 2, 4],
        "high_mid_q": [0.8, 1.6, 6],
        "high_shelf_freq": [8000, 10000, 12000],
        "high_shelf_gain": [-3, 1.5, 2, 4],
        "lpf_freq": [5000, 8000, 12000],
    },
    "compressor": {
        "threshold": [-12, -18, -24, -30, -36, -48],
        "ratio": [2, 3, 4, 6, 8, 12],
        "attack": [3, 10, 25, 60],
        "release": [40, 100, 180, 500],
        "knee": [3, 6, 12],
        "sc_hpf": [50, 80, 120, 200],
        "makeup": [1, 2, 3, 6],
        "mix": [25, 50, 80],
    },
    "reverb": {
        "decay_time": [0.5, 0.8, 1.6, 2.4, 5],
        "predelay": [15, 40, 70, 120],
        "room_size": [20, 45, 75],
        "damping": [2500, 4000, 7000, 12000],
        "low_cut": [60, 100, 180],
        "mix": [12, 18, 28, 40],
    },
    "delay": {
        "sync_mode": ["Free_ms", "Tempo_Sync"],
        "delay_time": [80, 150, 250, 480],
        "sync_div": ["1/16", "1/8", "1/8D", "1/4", "1/4D", "1/2"],
        "feedback": [12, 25, 40, 55],
        "filter_cutoff": [1200, 2500, 5000, 9000],
        "ping_pong": ["Off", "On"],
        "mix": [15, 22, 35],
    },
    "saturator": {
        "drive": [3, 6, 10, 16],
        "curve_type": ["Tape", "Tube", "SoftClip", "HardClip"],
        "tone": [-30, -10, 15, 40],
        "output_gain": [-6, -2, 0, 3],
        "mix": [30, 50, 100],
    },
    "limiter": {
        "threshold": [-3, -6, -9, -14],
        "ceiling": [-0.5, -1, -2],
        "release": [20, 45, 90, 180],
    },
}

COMPOUNDS = [
    ("compressor", [("threshold", -18), ("ratio", 4), ("attack", 15), ("release", 120), ("makeup", 3)]),
    ("compressor", [("threshold", -24), ("ratio", 6), ("knee", 6), ("mix", 40)], 122),
    ("parametric_eq", [("low_mid_freq", 300), ("low_mid_gain", -3), ("low_mid_q", 1.4)]),
    ("parametric_eq", [("hpf_active", "On"), ("hpf_freq", 80)]),
    ("parametric_eq", [("high_shelf_freq", 10000), ("high_shelf_gain", 2)]),
    ("parametric_eq", [("high_mid_freq", 3500), ("high_mid_gain", -2), ("high_mid_q", 2)]),
    ("subtractive_synth", [("osc1_wave", "Saw"), ("cutoff", 2200), ("resonance", 28)]),
    ("subtractive_synth", [("amp_attack", 800), ("amp_release", 2000), ("cutoff", 1400), ("unison_detune", 18)]),
    ("subtractive_synth", [("osc2_semi", -12), ("cutoff", 180), ("amp_sustain", 75)]),
    ("reverb", [("decay_time", 0.8), ("predelay", 40), ("mix", 15)]),
    ("reverb", [("decay_time", 2.4), ("damping", 4000), ("low_cut", 120), ("mix", 18)]),
    ("delay", [("sync_mode", "Tempo_Sync"), ("sync_div", "1/8D"), ("feedback", 28), ("mix", 18)]),
    ("delay", [("sync_mode", "Free_ms"), ("delay_time", 180), ("feedback", 22), ("filter_cutoff", 3500)]),
    ("saturator", [("curve_type", "Tape"), ("drive", 6), ("mix", 40), ("output_gain", -2)]),
    ("limiter", [("threshold", -6), ("ceiling", -1), ("release", 50)]),
    ("compressor", [("sc_hpf", 90), ("threshold", -20), ("ratio", 4)], 110),
]

RELATIVE = [
    ("subtractive_synth", "cutoff", 1, "Open the cutoff a bit so the lead gets brighter."),
    ("subtractive_synth", "cutoff", -1, "Close the cutoff so the pad sits further back."),
    ("subtractive_synth", "resonance", 1, "Raise the resonance until the filter starts to bite."),
    ("subtractive_synth", "resonance", -1, "Lower the resonance so the lead is less peaky."),
    ("subtractive_synth", "amp_release", -1, "Shorten the amp release so notes do not ring."),
    ("subtractive_synth", "amp_release", 1, "Lengthen the amp release for a longer tail."),
    ("subtractive_synth", "amp_attack", 1, "Lengthen the amp attack for a slower fade in."),
    ("subtractive_synth", "amp_attack", -1, "Shorten the amp attack so the bass speaks faster."),
    ("subtractive_synth", "amp_sustain", 1, "Raise the amp sustain so the note holds."),
    ("subtractive_synth", "amp_sustain", -1, "Lower the amp sustain for a shorter body."),
    ("subtractive_synth", "amp_decay", -1, "Shorten the amp decay for a tighter pluck."),
    ("subtractive_synth", "amp_decay", 1, "Lengthen the amp decay."),
    ("subtractive_synth", "noise_level", -1, "Lower the noise level."),
    ("subtractive_synth", "noise_level", 1, "Raise the noise level a little."),
    ("subtractive_synth", "unison_detune", 1, "Raise the unison detune for a wider pad."),
    ("subtractive_synth", "unison_detune", -1, "Lower the unison detune for a tighter voice."),
    ("subtractive_synth", "glide", -1, "Shorten the glide time."),
    ("subtractive_synth", "glide", 1, "Lengthen the glide time."),
    ("subtractive_synth", "filter_env_amt", 1, "Raise the filter envelope amount."),
    ("subtractive_synth", "filter_env_amt", -1, "Lower the filter envelope amount."),
    ("subtractive_synth", "lfo1_rate", 1, "Raise the LFO rate."),
    ("subtractive_synth", "lfo1_rate", -1, "Lower the LFO rate."),
    ("subtractive_synth", "lfo1_depth", 1, "Raise the LFO depth."),
    ("subtractive_synth", "lfo1_depth", -1, "Lower the LFO depth."),
    ("subtractive_synth", "osc_mix", 1, "Raise the oscillator mix."),
    ("subtractive_synth", "osc_mix", -1, "Lower the oscillator mix."),
    ("subtractive_synth", "filter_attack", 1, "Lengthen the filter attack."),
    ("subtractive_synth", "filter_decay", -1, "Shorten the filter decay."),
    ("subtractive_synth", "filter_sustain", 1, "Raise the filter sustain."),
    ("parametric_eq", "low_mid_gain", -1, "Cut the low-mid gain to clear the mud."),
    ("parametric_eq", "high_shelf_gain", 1, "Boost the high-shelf gain a little."),
    ("parametric_eq", "hpf_freq", 1, "Raise the high-pass frequency a bit."),
    ("parametric_eq", "lpf_freq", -1, "Lower the low-pass frequency to take the edge off."),
    ("parametric_eq", "high_mid_gain", -1, "Cut the high-mid gain so the vocal is less harsh."),
    ("parametric_eq", "low_shelf_gain", 1, "Boost the low-shelf gain a little."),
    ("parametric_eq", "high_shelf_gain", -1, "Cut the high-shelf gain to darken the top."),
    ("parametric_eq", "low_mid_freq", -1, "Lower the low-mid frequency."),
    ("parametric_eq", "high_mid_freq", 1, "Raise the high-mid frequency."),
    ("compressor", "threshold", -1, "Lower the compressor threshold so it works harder."),
    ("compressor", "threshold", 1, "Raise the compressor threshold so only the peaks get caught."),
    ("compressor", "ratio", 1, "Raise the ratio for denser compression."),
    ("compressor", "ratio", -1, "Lower the ratio to ease the compression."),
    ("compressor", "attack", 1, "Lengthen the compressor attack so the transient still punches."),
    ("compressor", "attack", -1, "Shorten the compressor attack to catch the click."),
    ("compressor", "release", -1, "Shorten the compressor release so it recovers faster."),
    ("compressor", "release", 1, "Lengthen the compressor release for a smoother recovery."),
    ("compressor", "makeup", 1, "Raise the makeup gain a little."),
    ("compressor", "mix", 1, "Raise the compressor mix."),
    ("compressor", "knee", 1, "Raise the compressor knee."),
    ("compressor", "sc_hpf", 1, "Raise the sidechain high-pass."),
    ("reverb", "decay_time", -1, "Shorten the reverb decay for a tighter room."),
    ("reverb", "decay_time", 1, "Lengthen the reverb decay for a bigger hall."),
    ("reverb", "damping", -1, "Darken the reverb damping."),
    ("reverb", "damping", 1, "Brighten the reverb damping."),
    ("reverb", "mix", -1, "Lower the reverb mix."),
    ("reverb", "predelay", 1, "Lengthen the pre-delay."),
    ("reverb", "low_cut", 1, "Raise the reverb bass trim."),
    ("reverb", "room_size", 1, "Raise the room size."),
    ("reverb", "room_size", -1, "Lower the room size."),
    ("delay", "feedback", -1, "Lower the delay feedback."),
    ("delay", "feedback", 1, "Raise the delay feedback."),
    ("delay", "filter_cutoff", -1, "Darken the delay cutoff."),
    ("delay", "mix", -1, "Lower the delay mix."),
    ("delay", "delay_time", -1, "Shorten the delay time."),
    ("delay", "delay_time", 1, "Lengthen the delay time."),
    ("saturator", "drive", 1, "Raise the drive."),
    ("saturator", "drive", -1, "Lower the drive."),
    ("saturator", "tone", -1, "Darken the saturation tone."),
    ("saturator", "mix", -1, "Lower the saturation mix."),
    ("saturator", "output_gain", -1, "Lower the saturator output."),
    ("limiter", "threshold", -1, "Lower the limiter threshold."),
    ("limiter", "ceiling", -1, "Lower the limiter ceiling."),
    ("limiter", "release", -1, "Shorten the limiter release."),
    ("limiter", "release", 1, "Lengthen the limiter release."),
]

AUTOS = [
    ("subtractive_synth", "cutoff", 400, 4000, 4, None),
    ("subtractive_synth", "cutoff", 180, 2200, 8, None),
    ("subtractive_synth", "cutoff", 300, 3000, 4, 120),
    ("subtractive_synth", "resonance", 10, 60, 4, None),
    ("parametric_eq", "high_shelf_gain", -2, 3, 4, None),
    ("reverb", "mix", 8, 30, 4, None),
    ("delay", "feedback", 12, 45, 2, None),
    ("saturator", "drive", 2, 14, 4, None),
    ("compressor", "threshold", -30, -12, 4, 128),
]

EDITS = [
    ("quantize", "1/16", "Quantize the clip to 1/16."),
    ("quantize", "1/8", "Quantize the clip to 1/8."),
    ("quantize", "1/4", "Quantize the clip to 1/4."),
    ("humanize", 0.15, "Humanize the clip to depth 0.15."),
    ("humanize", 0.35, "Humanize the clip to depth 0.35."),
    ("humanize", 0.55, "Humanize the clip to depth 0.55."),
    ("transpose", 3, "Transpose the clip by 3 semitones."),
    ("transpose", -5, "Transpose the clip down by -5 semitones."),
    ("transpose", 12, "Transpose the clip by 12 semitones."),
    ("transpose", -12, "Transpose the clip down by -12 semitones."),
    ("velocity", 1.15, "Scale velocities by 1.15."),
    ("velocity", 0.8, "Scale velocities by 0.8."),
    ("velocity", 1.3, "Scale velocities by 1.3."),
]


def fmt(value) -> str:
    if isinstance(value, str):
        return value
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.2f}".rstrip("0").rstrip(".")


def shown(unit: str, value) -> str:
    number = fmt(value)
    if unit == "%":
        return f"{number} percent"
    if unit == ":1":
        return f"{number}:1"
    if unit == "st":
        return f"{number} semitones"
    if unit == "s":
        return f"{number} s"
    if unit == "enum":
        return str(value)
    return f"{number} {unit}"


def join_and(bits: list[str]) -> str:
    if len(bits) == 1:
        return bits[0]
    if len(bits) == 2:
        return f"{bits[0]} and {bits[1]}"
    return ", ".join(bits[:-1]) + ", and " + bits[-1]


def normalize_prompt(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def cue_dirs(prompt: str) -> set[int]:
    found = set()
    for direction, words in CUES.items():
        for word in words:
            if re.search(rf"\b{word}\b", prompt, re.I):
                found.add(direction)
    return found


def stated_units(text: str) -> list[tuple[float, str]]:
    found = []
    for match in re.finditer(
        r"(-?\d+(?:\.\d+)?)\s+(kHz|Hz|dB|ms|semitones|percent|Q|s)\b",
        text,
        re.I,
    ):
        value = float(match.group(1))
        word = match.group(2).lower()
        if word == "khz":
            value *= 1000
            word = "hz"
        unit = {"hz": "Hz", "db": "dB", "ms": "ms", "semitones": "st", "percent": "%", "q": "Q", "s": "s"}[word]
        found.append((value, unit))
    for match in re.finditer(r"(-?\d+(?:\.\d+)?)\s*:\s*1\b", text):
        found.append((float(match.group(1)), ":1"))
    for match in re.finditer(r"(-?\d+(?:\.\d+)?)%", text):
        found.append((float(match.group(1)), "%"))
    return found


def mentions(text: str, label: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(label)}(?![A-Za-z0-9])", text) is not None


def spec_of(archetype: str, concept: str) -> dict:
    return DSP_ARCHETYPES[archetype][concept]


def absolute_op(archetype: str, concept: str, phys) -> dict:
    spec = spec_of(archetype, concept)
    if spec["curve"] == "stepped":
        if phys not in spec["scale"]:
            raise RuntimeError(f"{concept} has no {phys}")
    else:
        lo, hi = spec["scale"]
        if not lo <= float(phys) <= hi:
            raise RuntimeError(f"{concept} {phys} outside {spec['scale']}")
    return {"concept": concept, "mode": "absolute", "phys": phys}


def device_prompt(archetype: str, ops: list[dict], tempo: int | None = None) -> str:
    bits = []
    for op in ops:
        spec = spec_of(archetype, op["concept"])
        pretty = PRETTY[archetype, op["concept"]]
        if spec["unit"] == "enum" or float(op["phys"]) >= 0:
            bits.append(f"the {pretty} to {op['phys'] if spec['unit'] == 'enum' else shown(spec['unit'], op['phys'])}")
        else:
            bits.append(f"the {pretty} down to {shown(spec['unit'], op['phys'])}")
    sentence = "Set " + join_and(bits) + "."
    if tempo is not None:
        sentence = sentence[:-1] + f" at {tempo} BPM."
    return sentence


def vet_device(seed: dict) -> None:
    prompt = seed["prompt"]
    ops = seed["ops"]
    cues = cue_dirs(prompt)
    if any(op["mode"] == "relative" for op in ops):
        directions = {op["direction"] for op in ops}
        if any(op["mode"] != "relative" for op in ops) or cues != directions or stated_units(prompt):
            raise RuntimeError(f"bad relative prompt: {prompt} cues={cues}")
    elif cues:
        raise RuntimeError(f"absolute prompt has a relative cue: {prompt}")


def note(pitch, start, duration, velocity, role=None) -> dict:
    item = {
        "pitch": int(pitch),
        "start": round(float(start), 4),
        "duration": round(float(duration), 4),
        "velocity": int(velocity),
    }
    if role:
        item["role"] = role
    return item


def root_pc(name: str) -> int:
    return ROOTS[name]


def scale_pcs(root: str, mode: str) -> set[int]:
    base = root_pc(root)
    return {(base + step) % 12 for step in SCALES[mode]}


def chord_pcs(root: str, quality: str) -> set[int]:
    base = root_pc(root)
    return {(base + step) % 12 for step in CHORDS[quality]}


def house(bars: int) -> list[dict]:
    notes = []
    for bar in range(bars):
        origin = bar * 4
        for beat in range(4):
            notes.append(note(36, origin + beat, 0.4, 114, "kick"))
            notes.append(note(42, origin + beat, 0.2, 64, "closed_hat"))
            notes.append(note(42, origin + beat + 0.5, 0.2, 100, "closed_hat"))
        notes.append(note(39, origin + 1, 0.3, 106, "clap"))
        notes.append(note(39, origin + 3, 0.3, 106, "clap"))
    return notes


def techno(bars: int) -> list[dict]:
    notes = []
    for bar in range(bars):
        origin = bar * 4
        for beat in range(4):
            notes.append(note(36, origin + beat, 0.25, 118, "kick"))
        for step in range(16):
            notes.append(note(42, origin + step * 0.25, 0.12, 96 if step % 4 == 0 else 70, "closed_hat"))
        notes.append(note(39, origin + 1, 0.25, 100, "clap"))
        notes.append(note(39, origin + 3, 0.25, 100, "clap"))
        notes.append(note(46, origin + 3.5, 0.2, 90, "open_hat"))
    return notes


def boom(bars: int) -> list[dict]:
    notes = []
    for bar in range(bars):
        origin = bar * 4
        notes.append(note(36, origin, 0.35, 116, "kick"))
        notes.append(note(36, origin + 2.5, 0.25, 98, "kick"))
        notes.append(note(38, origin + 1, 0.3, 112, "snare"))
        notes.append(note(38, origin + 3, 0.3, 110, "snare"))
        for step in range(8):
            # Offbeats land late so the hat line is not a straight grid.
            start = origin + step * 0.5 + (0.04 if step % 2 else 0.0)
            notes.append(note(42, start, 0.15, 84 if step % 2 else 62, "closed_hat"))
    return notes


def trap(bars: int) -> list[dict]:
    notes = []
    for bar in range(bars):
        origin = bar * 4
        notes.append(note(36, origin, 0.3, 118, "kick"))
        notes.append(note(36, origin + 2.25, 0.2, 102, "kick"))
        notes.append(note(38, origin + 1, 0.25, 114, "snare"))
        notes.append(note(38, origin + 3, 0.25, 114, "snare"))
        for step in range(8):
            notes.append(note(42, origin + step * 0.5, 0.12, 72, "closed_hat"))
        if bar == bars - 1:
            for step in range(6):
                notes.append(note(42, origin + 3 + step * 0.125, 0.08, 64 + step * 6, "closed_hat"))
    return notes


def backbeat(bars: int) -> list[dict]:
    notes = []
    for bar in range(bars):
        origin = bar * 4
        notes.append(note(36, origin, 0.4, 116, "kick"))
        notes.append(note(36, origin + 2, 0.4, 108, "kick"))
        notes.append(note(38, origin + 1, 0.3, 112, "snare"))
        notes.append(note(38, origin + 3, 0.3, 110, "snare"))
    return notes


def ghosts(bars: int) -> list[dict]:
    notes = []
    for bar in range(bars):
        origin = bar * 4
        notes.append(note(38, origin + 0.75, 0.15, 42, "snare"))
        notes.append(note(38, origin + 2.75, 0.15, 36, "snare"))
    return notes


def melody(root: str, mode: str, bars: int, rhythm: str, swing: bool) -> list[dict]:
    ordered = [(root_pc(root) + step) % 12 for step in SCALES[mode]]
    step = 0.5 if rhythm == "eighth" else 1.0
    degrees = (0, 2, 4, 2, 5, 4, 2, 0)
    notes = []
    limit = bars * 4
    start = 0.0
    index = 0
    while start < limit - 1e-9 and len(notes) < 64:
        onset = start + (0.06 if swing and index % 2 else 0.0)
        duration = min(step * 0.85, limit - onset)
        if duration < 0.1:
            break
        pc = ordered[degrees[index % len(degrees)] % len(ordered)]
        notes.append(note(60 + pc, onset, duration, 80 + (index % 4) * 8))
        start += step
        index += 1
    return notes


def bass(root: str, mode: str, bars: int) -> list[dict]:
    ordered = [(root_pc(root) + step) % 12 for step in SCALES[mode]]
    degrees = (0, 4, 0, 3)
    notes = []
    for bar in range(bars):
        for index, offset in enumerate((0.0, 2.0)):
            pc = ordered[degrees[(bar + index) % len(degrees)]]
            notes.append(note(36 + pc, bar * 4 + offset, 1.4, 104))
    return notes


def chord_notes(root: str, mode: str, plan: list[list], bars: int) -> list[dict]:
    allowed = scale_pcs(root, mode)
    notes = []
    for name, quality, beat in plan:
        tones = chord_pcs(name, quality)
        if not tones <= allowed:
            raise RuntimeError(f"{name} {quality} is not in {root} {mode}")
        if beat + 4 > bars * 4:
            raise RuntimeError(f"chord at {beat} exceeds {bars} bars")
        base = 60 + root_pc(name)
        for interval in CHORDS[quality]:
            notes.append(note(base + interval, beat, 4.0, 88))
    return notes


def build_notes(seed: dict) -> list[dict]:
    pattern = seed["pattern"]
    bars = seed["bars"]
    if pattern == "house":
        return house(bars)
    if pattern == "techno":
        return techno(bars)
    if pattern == "boom":
        return boom(bars)
    if pattern == "trap":
        return trap(bars)
    if pattern == "backbeat":
        return backbeat(bars)
    if pattern == "ghost":
        return ghosts(bars)
    if pattern == "melody":
        return melody(seed["root"], seed["scale"], bars, seed["rhythm"], seed.get("swing", False))
    if pattern == "bass":
        return bass(seed["root"], seed["scale"], bars)
    if pattern == "chords":
        return chord_notes(seed["root"], seed["scale"], seed["chords"], bars)
    raise RuntimeError(pattern)


def matches_curve(change: dict, spec: dict, target) -> bool:
    if change["unit"] != spec["unit"] or change["name"] not in spec["aliases"]:
        return False
    if spec["curve"] == "stepped":
        return (
            change["phys"] == target
            and change["norm"] == round(physical_to_norm(target, spec), 4)
            and norm_to_physical(change["norm"], spec) == target
        )
    target_f = float(target)
    if abs(float(change["phys"]) - round(target_f, 2)) > 1e-9:
        return False
    if abs(float(change["norm"]) - round(physical_to_norm(target_f, spec), 4)) > 1e-9:
        return False
    decoded = float(norm_to_physical(change["norm"], spec))
    span = abs(float(spec["scale"][1]) - float(spec["scale"][0]))
    return abs(decoded - target_f) <= max(0.05, abs(target_f) * 0.015, span * 0.002)


def require_curve(change: dict, spec: dict, target, where: str) -> None:
    if matches_curve(change, spec, target):
        return
    decoded = norm_to_physical(change["norm"], spec)
    raise RuntimeError(
        f"{where}: target {target} phys {change['phys']} norm {change['norm']} decoded {decoded}"
    )


def close_stated(left: float, right: float) -> bool:
    return abs(left - right) <= max(0.02, abs(right) * 0.001)


def relative_change(params: dict, concept: str, direction: int) -> dict | None:
    name = find_concept(params, concept)
    if name is None:
        return None
    spec = params[name]["spec"]
    if spec["curve"] == "stepped":
        return None
    current_norm = float(params[name]["value"])
    current = float(norm_to_physical(current_norm, spec))
    lo, hi = (float(spec["scale"][0]), float(spec["scale"][1]))
    for step in (0.08, 0.15, 0.25, 0.4, 0.6):
        new_norm = clamp(current_norm + direction * step)
        if direction > 0 and new_norm <= current_norm:
            continue
        if direction < 0 and new_norm >= current_norm:
            continue
        phys = min(max(round(float(norm_to_physical(new_norm, spec)), 2), lo), hi)
        change = change_for(params, concept, phys)
        if change is None or not matches_curve(change, spec, change["phys"]):
            continue
        decoded = float(norm_to_physical(change["norm"], spec))
        moved = decoded > current and float(change["phys"]) > current
        if direction < 0:
            moved = decoded < current and float(change["phys"]) < current
        if moved:
            return change
    return None


def missing_text(archetype: str, ops: list[dict]) -> str:
    labels = [PRETTY[archetype, op["concept"]] for op in ops]
    if len(labels) == 1:
        return f"{labels[0]} is not on this device."
    return "Not on this device: " + ", ".join(labels) + "."


def hide_one(params: dict, ops: list[dict]) -> None:
    present = [op for op in ops if find_concept(params, op["concept"])]
    if len(present) < 2:
        raise RuntimeError("need two controls to hide one")
    name = find_concept(params, present[-1]["concept"])
    del params[name]


def collect_changes(params: dict, archetype: str, ops: list[dict]):
    pairs = []
    missing = []
    for op in ops:
        if find_concept(params, op["concept"]) is None:
            missing.append(op)
            continue
        spec = spec_of(archetype, op["concept"])
        if params[find_concept(params, op["concept"])]["spec"] is not spec:
            raise RuntimeError(f"device spec drifted for {op['concept']}")
        if op["mode"] == "absolute":
            change = change_for(params, op["concept"], op["phys"])
            if change is None:
                raise RuntimeError(f"present control refused: {op['concept']}")
            require_curve(change, spec, op["phys"], op["concept"])
        else:
            change = relative_change(params, op["concept"], op["direction"])
            if change is None:
                return None
        pairs.append((op, change))
    return pairs, missing


def shell(episode_id, request, context, turns, *, tempo, note_kind, allow_phys, preserve_time):
    return {
        "id": episode_id,
        "source": "daw",
        "request": request,
        "context": context,
        "turns": turns,
        "meter": [4, 4],
        "tempo": tempo,
        "note_kind": note_kind,
        "allow_phys": allow_phys,
        "preserve_time": preserve_time,
        "split_override": None,
    }


def actions_of(episode: dict, capability: str) -> list[dict]:
    found = []
    for turn in episode["turns"]:
        for action in turn["actions"]:
            if action["capability"] == capability:
                found.append(action)
    return found


def verify_tempo(episode: dict) -> None:
    prompt = episode["request"]
    stated = [float(item) for item in re.findall(r"(\d+(?:\.\d+)?)\s+BPM\b", prompt, re.I)]
    tempos = actions_of(episode, "transport.set_tempo")
    if not stated:
        if episode["tempo"] is not None or tempos:
            raise RuntimeError(f"unexpected tempo in {prompt}")
        return
    if len(stated) != 1 or len(tempos) != 1:
        raise RuntimeError(f"tempo mismatch in {prompt}")
    bpm = stated[0]
    if float(tempos[0]["args"]["bpm"]) != bpm or float(episode["tempo"]) != bpm:
        raise RuntimeError(f"tempo not applied in {prompt}")


def verify_visibility(episode: dict) -> None:
    seen = set()
    for turn in episode["turns"]:
        for action in turn["actions"]:
            cap = action["capability"]
            if cap == "plugin.params.set":
                for change in action["args"]["changes"]:
                    for key in ("name", "norm", "phys", "unit"):
                        if key not in change:
                            raise RuntimeError("change is missing a field")
                    if change["name"] not in seen:
                        raise RuntimeError(f"{change['name']} was set before it was seen")
            if cap == "plugin.automation.write" and action["args"]["name"] not in seen:
                raise RuntimeError("automation name was not on the device")
        for obs in turn.get("observations") or []:
            if obs.get("type") != "params":
                continue
            for entry in (obs.get("params") or {}).values():
                if "concept" in entry or "spec" in entry:
                    raise RuntimeError("observation leaked a private field")
            seen |= set(obs.get("params") or {})


def verify_edit_words(episode: dict) -> None:
    prompt = episode["request"]
    edits = actions_of(episode, "clip.notes.edit")
    writes = actions_of(episode, "clip.notes.write")
    for stem, op in (("quantiz", "quantize"), ("humaniz", "humanize"), ("transpos", "transpose"), ("velocit", "velocity")):
        if not re.search(stem, prompt, re.I):
            continue
        if writes or not edits or any(action["args"]["op"] != op for action in edits):
            raise RuntimeError(f"edit verb was not an edit: {prompt}")


def verify_labels(episode: dict, archetype: str, present: list[str], absent: list[str]) -> None:
    texts = [
        turn.get("text") or ""
        for turn in episode["turns"]
        if turn.get("code") == "missing_control"
    ]
    if not absent:
        if texts:
            raise RuntimeError("reported a missing control that was set")
        return
    if len(texts) != 1 or not texts[0].strip():
        raise RuntimeError("missing control was not reported")
    text = texts[0]
    report = next(turn for turn in episode["turns"] if turn.get("code") == "missing_control")
    if report["actions"]:
        raise RuntimeError("missing-control turn has actions")
    if episode["turns"].index(report) == 0:
        raise RuntimeError("report has no earlier action")
    for concept in absent:
        if not mentions(text, PRETTY[archetype, concept]):
            raise RuntimeError(f"report omits {concept}: {text}")
    for concept in present:
        if mentions(text, PRETTY[archetype, concept]):
            raise RuntimeError(f"report names a set control: {text}")


def verify_device(episode: dict, seed: dict, params: dict, pairs, missing) -> None:
    archetype = seed["archetype"]
    prompt = episode["request"]
    present = [op["concept"] for op, _change in pairs]
    absent = [op["concept"] for op in missing]
    if any(find_concept(params, concept) is None for concept in present):
        raise RuntimeError("refused a control that is on the device")
    if any(find_concept(params, concept) is not None for concept in absent):
        raise RuntimeError("reported a control that is on the device")
    verify_labels(episode, archetype, present, absent)
    stated = stated_units(prompt)
    changes = [change for _op, change in pairs]
    for value, unit in stated:
        hit = any(
            change["unit"] == unit and not isinstance(change["phys"], str) and close_stated(float(change["phys"]), value)
            for change in changes
        )
        missed = any(
            spec_of(archetype, op["concept"])["unit"] == unit
            and spec_of(archetype, op["concept"])["curve"] != "stepped"
            and close_stated(float(op["phys"]), value)
            for op in missing
        )
        if not hit and not missed:
            raise RuntimeError(f"stated {value} {unit} was not applied in {prompt}")
    for op, change in pairs:
        spec = spec_of(archetype, op["concept"])
        if op["mode"] == "absolute":
            require_curve(change, spec, op["phys"], prompt)
            if spec["curve"] == "stepped":
                if str(op["phys"]) not in prompt:
                    raise RuntimeError(prompt)
            elif not any(unit == spec["unit"] and close_stated(value, float(op["phys"])) for value, unit in stated):
                raise RuntimeError(f"prompt omits {op['phys']} {spec['unit']}: {prompt}")
        else:
            require_curve(change, spec, change["phys"], prompt)
            if stated:
                raise RuntimeError(f"relative prompt states a number: {prompt}")
            current = float(norm_to_physical(params[change["name"]]["value"], spec))
            decoded = float(norm_to_physical(change["norm"], spec))
            if op["direction"] > 0 and not (decoded > current and float(change["phys"]) > current):
                raise RuntimeError(f"relative move did not rise: {prompt}")
            if op["direction"] < 0 and not (decoded < current and float(change["phys"]) < current):
                raise RuntimeError(f"relative move did not fall: {prompt}")
    sets = actions_of(episode, "plugin.params.set")
    if pairs and (len(sets) != 1 or len(sets[0]["args"]["changes"]) != len(pairs)):
        raise RuntimeError("set action does not match the plan")
    if not pairs and sets:
        raise RuntimeError("set a control that is absent")


def verify_notes(episode: dict, seed: dict, notes: list[dict]) -> None:
    prompt = episode["request"]
    bars = [int(item) for item in re.findall(r"(\d+)\s+bars\b", prompt)]
    if len(bars) != 1 or bars[0] > 8 or bars[0] != seed["bars"]:
        raise RuntimeError(f"bar count mismatch: {prompt}")
    limit = bars[0] * 4
    if not notes or len(notes) > 64:
        raise RuntimeError(f"note cap: {prompt}")
    for item in notes:
        if item["start"] < 0 or item["start"] + item["duration"] > limit + 1e-6:
            raise RuntimeError(f"note outside {bars[0]} bars: {item}")
        if not 0 <= item["pitch"] <= 127 or not 1 <= item["velocity"] <= 127 or item["duration"] <= 0:
            raise RuntimeError(f"bad note: {item}")
    if max(item["start"] for item in notes) < limit - 4:
        raise RuntimeError(f"phrase does not reach the last bar: {prompt}")
    key = re.search(
        r"\bin\s+([A-G](?:#|b)?)\s+(major|minor|dorian|mixolydian|lydian|phrygian)\b",
        prompt,
    )
    if key:
        allowed = scale_pcs(key.group(1), key.group(2).lower())
        for item in notes:
            if item.get("role") in DRUMS:
                continue
            if item["pitch"] % 12 not in allowed:
                raise RuntimeError(f"pitch {item['pitch']} leaves {key.group(0)}")
    for match in re.finditer(
        r"([A-G](?:#|b)?)\s+(minor|major)\s+chord\s+starting\s+at\s+beat\s+(\d+(?:\.\d+)?)",
        prompt,
    ):
        need = chord_pcs(match.group(1), match.group(2).lower())
        beat = float(match.group(3))
        got = {item["pitch"] % 12 for item in notes if abs(item["start"] - beat) < 1e-3}
        if not need <= got:
            raise RuntimeError(f"chord at beat {beat} is incomplete")
    if episode["note_kind"] == "drum":
        for item in notes:
            role = item.get("role")
            if role not in DRUMS or item["pitch"] != DRUMS[role]:
                raise RuntimeError(f"drum pitch mismatch: {item}")
    if re.search(r"\bghost\b", prompt, re.I):
        writes = actions_of(episode, "clip.notes.write")
        if len(writes) != 1 or writes[0]["args"]["mode"] != "merge":
            raise RuntimeError("ghost notes must be a merge")
        if any(item["role"] != "snare" or item["pitch"] != 38 or item["velocity"] > 60 for item in notes):
            raise RuntimeError("ghost write replaced the clip")
    if re.search(r"swung|off-grid|swing", prompt, re.I) and not episode["preserve_time"]:
        raise RuntimeError("swing was straightened")


def verify_episode(episode: dict) -> None:
    if episode["source"] != "daw" or episode["note_kind"] not in ("tonal", "drum", "none"):
        raise RuntimeError("bad episode header")
    if not episode["turns"] or not episode["request"]:
        raise RuntimeError("empty episode")
    has_phys = bool(actions_of(episode, "plugin.params.set") or actions_of(episode, "plugin.automation.write"))
    if bool(episode["allow_phys"]) is not has_phys:
        raise RuntimeError("allow_phys does not match the actions")
    if episode["note_kind"] == "drum" and not episode["preserve_time"]:
        raise RuntimeError("drum time was not preserved")
    verify_tempo(episode)
    verify_visibility(episode)
    verify_edit_words(episode)
    for action in actions_of(episode, "clip.notes.write"):
        if action["args"]["mode"] not in ("replace", "merge"):
            raise RuntimeError("bad note mode")


def realize_device(seed: dict, rng: random.Random, episode_id: str, omit: float, hide: bool):
    params = build_device(rng, seed["archetype"], omit_prob=0.0 if hide else omit)
    if hide:
        hide_one(params, seed["ops"])
    got = collect_changes(params, seed["archetype"], seed["ops"])
    if got is None:
        return None
    pairs, missing = got
    track = rng.randint(1, 16)
    device = rng.randint(0, 4)
    turns = [{
        "actions": [{"capability": "plugin.params.inspect", "args": {"track": track, "device": device}}],
        "observations": [{"type": "params", "params": surface_params(params)}],
        "text": "",
    }]
    actions = []
    tempo = seed.get("tempo")
    if tempo is not None:
        actions.append({"capability": "transport.set_tempo", "args": {"bpm": tempo}})
    if pairs:
        actions.append({
            "capability": "plugin.params.set",
            "args": {"track": track, "device": device, "changes": [change for _op, change in pairs]},
        })
    if actions:
        turns.append({"actions": actions, "observations": [], "text": ""})
    if missing:
        turns.append({
            "actions": [],
            "observations": [],
            "text": missing_text(seed["archetype"], missing),
            "code": "missing_control",
        })
    episode = shell(
        episode_id,
        seed["prompt"],
        {"track": track, "device": device},
        turns,
        tempo=tempo,
        note_kind="none",
        allow_phys=bool(pairs),
        preserve_time=False,
    )
    verify_episode(episode)
    verify_device(episode, seed, params, pairs, missing)
    return episode


def realize_midi(seed: dict, rng: random.Random, episode_id: str) -> dict:
    notes = build_notes(seed)
    track = rng.randint(1, 8)
    slot = rng.randint(0, 3)
    actions = []
    tempo = seed.get("tempo")
    if tempo is not None:
        actions.append({"capability": "transport.set_tempo", "args": {"bpm": tempo}})
    actions.append({
        "capability": "clip.notes.write",
        "args": {
            "track": track,
            "slot": slot,
            "mode": seed.get("clip_mode", "replace"),
            "notes": notes,
        },
    })
    swing = bool(seed.get("swing"))
    episode = shell(
        episode_id,
        seed["prompt"],
        {"track": track, "slot": slot},
        [{"actions": actions, "observations": [], "text": ""}],
        tempo=tempo,
        note_kind=seed["note_kind"],
        allow_phys=False,
        preserve_time=seed["note_kind"] == "drum" or swing,
    )
    verify_episode(episode)
    verify_notes(episode, seed, notes)
    return episode


def realize_edit(seed: dict, rng: random.Random, episode_id: str) -> dict:
    amount = seed["amount"]
    token = amount if isinstance(amount, str) else fmt(amount)
    if not re.search(rf"(?<![\d.]){re.escape(token)}(?!\d)", seed["prompt"]):
        raise RuntimeError(f"edit amount missing from {seed['prompt']}")
    action = {
        "capability": "clip.notes.edit",
        "args": {
            "track": rng.randint(1, 8),
            "slot": rng.randint(0, 3),
            "op": seed["op"],
            "amount": amount,
        },
    }
    episode = shell(
        episode_id,
        seed["prompt"],
        {"track": action["args"]["track"], "slot": action["args"]["slot"]},
        [{"actions": [action], "observations": [], "text": ""}],
        tempo=None,
        note_kind="none",
        allow_phys=False,
        preserve_time=False,
    )
    verify_episode(episode)
    return episode


def realize_auto(seed: dict, rng: random.Random, episode_id: str) -> dict:
    archetype = seed["archetype"]
    concept = seed["concept"]
    spec = spec_of(archetype, concept)
    params = build_device(rng, archetype, omit_prob=0.0)
    start = change_for(params, concept, seed["start"])
    end = change_for(params, concept, seed["end"])
    if start is None or end is None or start["name"] != end["name"]:
        raise RuntimeError(seed["prompt"])
    require_curve(start, spec, seed["start"], seed["prompt"])
    require_curve(end, spec, seed["end"], seed["prompt"])
    track = rng.randint(1, 8)
    device = rng.randint(0, 3)
    bars = seed["bars"]
    points = [
        {"beat": 0, "norm": start["norm"], "phys": start["phys"]},
        {"beat": bars * 4, "norm": end["norm"], "phys": end["phys"]},
    ]
    actions = []
    tempo = seed.get("tempo")
    if tempo is not None:
        actions.append({"capability": "transport.set_tempo", "args": {"bpm": tempo}})
    actions.append({
        "capability": "plugin.automation.write",
        "args": {"track": track, "device": device, "name": start["name"], "points": points},
    })
    turns = [
        {
            "actions": [{"capability": "plugin.params.inspect", "args": {"track": track, "device": device}}],
            "observations": [{"type": "params", "params": surface_params(params)}],
            "text": "",
        },
        {"actions": actions, "observations": [], "text": ""},
    ]
    episode = shell(
        episode_id,
        seed["prompt"],
        {"track": track, "device": device},
        turns,
        tempo=tempo,
        note_kind="none",
        allow_phys=True,
        preserve_time=False,
    )
    verify_episode(episode)
    stated = [(value, unit) for value, unit in stated_units(seed["prompt"]) if unit == spec["unit"]]
    if len(stated) < 2 or not close_stated(stated[0][0], float(seed["start"])) or not close_stated(stated[1][0], float(seed["end"])):
        raise RuntimeError(f"automation endpoints drifted: {seed['prompt']}")
    if points[-1]["beat"] != bars * 4:
        raise RuntimeError("automation length drifted")
    return episode


def singles() -> list[dict]:
    seeds = []
    for archetype, concepts in SINGLES.items():
        for concept, values in concepts.items():
            for value in values:
                ops = [absolute_op(archetype, concept, value)]
                seeds.append({
                    "category": "device_edit",
                    "archetype": archetype,
                    "kind": "device",
                    "prompt": device_prompt(archetype, ops),
                    "ops": ops,
                })
    return seeds


def compounds() -> list[dict]:
    seeds = []
    for row in COMPOUNDS:
        tempo = row[2] if len(row) == 3 else None
        archetype, pairs = row[0], row[1]
        ops = [absolute_op(archetype, concept, phys) for concept, phys in pairs]
        seeds.append({
            "category": "compound_edit",
            "archetype": archetype,
            "kind": "device",
            "prompt": device_prompt(archetype, ops, tempo),
            "ops": ops,
            "tempo": tempo,
        })
    return seeds


def relatives() -> list[dict]:
    seeds = []
    for archetype, concept, direction, prompt in RELATIVE:
        spec = spec_of(archetype, concept)
        if spec["curve"] == "stepped":
            raise RuntimeError(concept)
        seeds.append({
            "category": "device_edit",
            "archetype": archetype,
            "kind": "device",
            "prompt": prompt,
            "ops": [{"concept": concept, "mode": "relative", "direction": direction}],
        })
    return seeds


def music() -> list[dict]:
    seeds = []

    def add(prompt, **fields):
        seeds.append({"category": "midi_edit", "archetype": None, "kind": "midi", "prompt": prompt, **fields})

    def tempo_suffix(tempo):
        return f" at {tempo} BPM" if tempo else ""

    for bars, tempo in ((2, 122), (4, 124), (4, None), (1, 128)):
        add(
            f"Write {bars} bars of 4/4 house drums{tempo_suffix(tempo)}.",
            pattern="house", bars=bars, tempo=tempo, note_kind="drum",
        )
    for bars, tempo in ((1, 132), (2, 136), (2, None)):
        add(
            f"Write {bars} bars of 4/4 techno drums{tempo_suffix(tempo)}.",
            pattern="techno", bars=bars, tempo=tempo, note_kind="drum",
        )
    for bars, tempo in ((2, 92), (4, 96), (4, 88)):
        add(
            f"Write {bars} bars of 4/4 swung boom-bap drums at {tempo} BPM.",
            pattern="boom", bars=bars, tempo=tempo, note_kind="drum", swing=True,
        )
    for bars, tempo in ((2, 140), (4, 150), (2, None)):
        add(
            f"Write {bars} bars of 4/4 trap drums{tempo_suffix(tempo)}.",
            pattern="trap", bars=bars, tempo=tempo, note_kind="drum",
        )
    for bars, tempo in ((2, 100), (4, None)):
        add(
            f"Write {bars} bars of 4/4 backbeat drums{tempo_suffix(tempo)}.",
            pattern="backbeat", bars=bars, tempo=tempo, note_kind="drum",
        )
    for bars in (1, 2, 4):
        add(
            f"Add ghost snares across {bars} bars of 4/4.",
            pattern="ghost", bars=bars, tempo=None, note_kind="drum", clip_mode="merge",
        )
    tonal = [
        ("A", "minor", 4, "eighth", False, 122),
        ("A", "minor", 2, "eighth", True, 96),
        ("D", "dorian", 4, "eighth", False, None),
        ("D", "dorian", 2, "quarter", True, 110),
        ("C", "major", 4, "quarter", False, 120),
        ("E", "phrygian", 2, "eighth", False, None),
        ("F#", "minor", 4, "eighth", False, 128),
        ("G", "mixolydian", 4, "quarter", False, None),
        ("Bb", "major", 2, "eighth", False, 104),
        ("F", "lydian", 8, "quarter", False, 118),
        ("E", "minor", 4, "eighth", True, None),
    ]
    for root, scale, bars, rhythm, swing, tempo in tonal:
        feel = "swung " if swing else ""
        add(
            f"Write {bars} bars of 4/4 {feel}{rhythm} notes in {root} {scale}{tempo_suffix(tempo)}.",
            pattern="melody", bars=bars, tempo=tempo, note_kind="tonal",
            root=root, scale=scale, rhythm=rhythm, swing=swing,
        )
    for root, scale, bars, tempo in (
        ("A", "minor", 4, 122),
        ("D", "dorian", 4, None),
        ("F#", "minor", 2, 130),
        ("C", "major", 4, 100),
    ):
        add(
            f"Write {bars} bars of 4/4 bass notes in {root} {scale}{tempo_suffix(tempo)}.",
            pattern="bass", bars=bars, tempo=tempo, note_kind="tonal", root=root, scale=scale,
        )
    progressions = [
        ("A", "minor", 4, [["A", "minor", 0], ["F", "major", 4], ["C", "major", 8], ["G", "major", 12]], 96),
        ("D", "dorian", 4, [["D", "minor", 0], ["F", "major", 4], ["C", "major", 8], ["G", "major", 12]], None),
        ("C", "major", 4, [["C", "major", 0], ["G", "major", 4], ["A", "minor", 8], ["F", "major", 12]], 120),
        ("E", "minor", 2, [["E", "minor", 0], ["C", "major", 4]], 110),
        ("F#", "minor", 4, [["F#", "minor", 0], ["D", "major", 4], ["A", "major", 8], ["E", "major", 12]], 124),
    ]
    for root, scale, bars, plan, tempo in progressions:
        chord_notes(root, scale, plan, bars)
        listed = ", ".join(
            f"{name} {quality} chord starting at beat {fmt(beat)}" for name, quality, beat in plan
        )
        add(
            f"Write {bars} bars of 4/4 in {root} {scale}. {listed}{tempo_suffix(tempo)}.",
            pattern="chords", bars=bars, tempo=tempo, note_kind="tonal",
            root=root, scale=scale, chords=plan,
        )
    return seeds


def edits() -> list[dict]:
    seeds = []
    for op, amount, prompt in EDITS:
        seeds.append({
            "category": "note_edit",
            "archetype": None,
            "kind": "edit",
            "prompt": prompt,
            "op": op,
            "amount": amount,
        })
    return seeds


def automations() -> list[dict]:
    seeds = []
    for archetype, concept, start, end, bars, tempo in AUTOS:
        absolute_op(archetype, concept, start)
        absolute_op(archetype, concept, end)
        spec = spec_of(archetype, concept)
        suffix = f" at {tempo} BPM" if tempo else ""
        prompt = (
            f"Automate the {PRETTY[archetype, concept]} from {shown(spec['unit'], start)} "
            f"to {shown(spec['unit'], end)} across {bars} bars{suffix}."
        )
        seeds.append({
            "category": "automation",
            "archetype": archetype,
            "kind": "automation",
            "prompt": prompt,
            "concept": concept,
            "start": start,
            "end": end,
            "bars": bars,
            "tempo": tempo,
        })
    return seeds


def catalog() -> tuple[list[dict], list[tuple]]:
    if cue_dirs("Open the filter and also drop it to 800 Hz.") != {1, -1}:
        raise RuntimeError("contradiction detector is blind")
    device = singles() + compounds() + relatives()
    for seed in device:
        vet_device(seed)
        if seed.get("tempo") is None:
            seed.pop("tempo", None)
    songs = music()
    plans = device + songs + edits() + automations()
    seen = {}
    for seed in plans:
        key = normalize_prompt(seed["prompt"])
        if not key or key in seen:
            raise RuntimeError(f"duplicate prompt: {seed['prompt']}")
        seen[key] = seed["prompt"]
    jobs = [(seed, 0.0, False) for seed in device]
    for seed in device:
        if seed["category"] == "compound_edit":
            jobs.append((seed, 0.0, True))
            jobs.append((seed, 0.15, False))
    jobs.extend((seed, 0.0, False) for seed in plans if seed["kind"] != "device")
    return plans, jobs


def realize(seed: dict, episode_id: str, omit: float, hide: bool):
    kind = seed["kind"]
    if kind == "device":
        for attempt in range(8):
            rng = random.Random(f"{episode_id}:{omit}:{hide}:{attempt}")
            episode = realize_device(seed, rng, episode_id, omit, hide)
            if episode is not None:
                return episode
        raise RuntimeError(f"rejected {seed['prompt']}")
    if omit or hide:
        raise RuntimeError("non-device job was resampled as a device")
    rng = random.Random(episode_id)
    if kind == "midi":
        return realize_midi(seed, rng, episode_id)
    if kind == "edit":
        return realize_edit(seed, rng, episode_id)
    if kind == "automation":
        return realize_auto(seed, rng, episode_id)
    raise RuntimeError(kind)


def dataset_ok(episodes: list[dict]) -> None:
    if len(episodes) < 240:
        raise RuntimeError(f"only {len(episodes)} episodes")
    if not any(item["note_kind"] == "drum" for item in episodes):
        raise RuntimeError("no drums")
    if not any(item["note_kind"] == "tonal" for item in episodes):
        raise RuntimeError("no tonal episodes")
    if not any(action["capability"] == "clip.notes.edit" for item in episodes for action in actions_of(item, "clip.notes.edit")):
        raise RuntimeError("no edit")
    merges = [
        action for item in episodes for action in actions_of(item, "clip.notes.write") if action["args"]["mode"] == "merge"
    ]
    if not merges:
        raise RuntimeError("no merge")
    partial = False
    for item in episodes:
        sets = bool(actions_of(item, "plugin.params.set"))
        missing = any(turn.get("code") == "missing_control" and turn.get("text") and not turn["actions"] for turn in item["turns"])
        partial = partial or (sets and missing)
    if not partial:
        raise RuntimeError("no partial")
    if not any(re.search(r"compressor threshold(?: down)? to -18 dB", item["request"]) for item in episodes):
        raise RuntimeError("missing the threshold spot check")


def write_outputs(seeds: list[dict], episodes: list[dict]) -> None:
    STATE_FILE.write_text(json.dumps({"next_idx": 0, "mode": "verified-offline"}) + "\n", encoding="utf-8")
    SEED_FILE.write_text(json.dumps(seeds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with OUTPUT_FILE.open("w", encoding="utf-8") as handle:
        for episode in episodes:
            handle.write(json.dumps(episode, ensure_ascii=False) + "\n")


def teacher_change(raw: str, archetype: str) -> dict:
    """Ask was for a concept and a physical target. A 0–1 float is rejected."""
    decision = json.loads(raw)
    if any(key in decision for key in ("norm", "value", "normalized")):
        raise RuntimeError("teacher must not supply a normalized float")
    if "concept" not in decision or "phys" not in decision:
        raise RuntimeError("teacher must supply a concept and a physical target")
    params = build_device(random.Random(0), archetype, omit_prob=0.0)
    change = change_for(params, decision["concept"], decision["phys"])
    if change is None:
        raise RuntimeError("concept is not on the device")
    require_curve(change, spec_of(archetype, decision["concept"]), decision["phys"], "teacher")
    return change


def main() -> None:
    parser = argparse.ArgumentParser(description="Write verified DAW episodes. Offline unless --teacher is set.")
    parser.add_argument(
        "--teacher",
        action="store_true",
        help="Read one JSON object with concept and phys from stdin. A normalized float is rejected.",
    )
    parser.add_argument("--archetype", default="compressor")
    args = parser.parse_args()
    if args.teacher:
        print(
            'Send {"concept": "threshold", "phys": -18}. Do not send a normalized float.',
            file=sys.stderr,
        )
        print(json.dumps(teacher_change(sys.stdin.read(), args.archetype), ensure_ascii=False))
        return
    STATE_FILE.write_text(json.dumps({"next_idx": 0, "mode": "verified-offline"}) + "\n", encoding="utf-8")
    seeds, jobs = catalog()
    episodes = []
    for seed, omit, hide in jobs:
        episode_id = f"daw-{len(episodes):04d}"
        episode = realize(seed, episode_id, omit, hide)
        episode["id"] = episode_id
        episodes.append(episode)
    dataset_ok(episodes)
    write_outputs(seeds, episodes)
    print(f"Wrote {len(episodes)} episodes from {len(seeds)} prompts.")


if __name__ == "__main__":
    main()
