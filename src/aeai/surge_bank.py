"""Surge XT factory patches as plugin parameter changes.

data/raw/surge/patches.jsonl is extracted from resources/data/patches_factory
in https://github.com/surge-synthesizer/surge (GPL-3.0-or-later). Third-party
banks in that repository are not included. Display values follow Parameter.cpp:
audible frequency is 440 * 2^(semitones/12), envelope time is 2^raw seconds,
percent is the stored 0–1 value times 100, and oscillator level is
clamp(18 * log2(amplitude), -192, 96) dB.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "surge" / "patches.jsonl"

_OSC = (
    "Classic",
    "Sine",
    "Wavetable",
    "S&H Noise",
    "Audio Input",
    "FM3",
    "FM2",
    "Window",
    "Modern",
    "String",
    "Twist",
    "Alias",
)
# sst-filters filter_type_names at the submodule Surge pins (e92d93a).
_FILTER = (
    "Off",
    "LP 12 dB",
    "LP 24 dB",
    "LP Legacy Ladder",
    "HP 12 dB",
    "HP 24 dB",
    "BP 12 dB",
    "N 12 dB",
    "FX Comb +",
    "FX Sample & Hold",
    "LP Vintage Ladder",
    "LP OB-Xd 12 dB",
    "LP OB-Xd 24 dB",
    "LP K35",
    "HP K35",
    "LP Diode Ladder",
    "LP Cutoff Warp",
    "HP Cutoff Warp",
    "N Cutoff Warp",
    "BP Cutoff Warp",
    "HP OB-Xd 12 dB",
    "N OB-Xd 12 dB",
    "BP OB-Xd 12 dB",
    "BP 24 dB",
    "N 24 dB",
    "FX Comb -",
    "FX Allpass",
    "FX Cutoff Warp AP",
    "LP Res Warp",
    "HP Res Warp",
    "N Res Warp",
    "BP Res Warp",
    "FX Res Warp AP",
    "MULTI Tri-pole",
    "MULTI Fast SVF",
    "MULTI Xpander",
)

# (name, kind). kind selects the Surge display curve.
_VOICE = (
    ("osc1_type", "osc"),
    ("osc1_octave", "octave"),
    ("osc1_pitch", "semi"),
    ("osc2_type", "osc"),
    ("osc2_octave", "octave"),
    ("osc2_pitch", "semi"),
    ("osc3_type", "osc"),
    ("level_o1", "db"),
    ("level_o2", "db"),
    ("level_o3", "db"),
    ("level_noise", "db"),
)
_FILTER_ENV = (
    ("filter1_type", "filter"),
    ("filter1_cutoff", "hz"),
    ("filter1_resonance", "percent"),
    ("filter1_envmod", "fmod"),
    ("env1_attack", "seconds"),
    ("env1_decay", "seconds"),
    ("env1_sustain", "percent"),
    ("env1_release", "seconds"),
    ("env2_attack", "seconds"),
    ("env2_decay", "seconds"),
    ("env2_sustain", "percent"),
    ("env2_release", "seconds"),
)

_CACHE: list[dict] | None = None


def _shown(value: float) -> int | float:
    if abs(value - round(value)) < 1e-6:
        return int(round(value))
    return round(value, 4)


def _norm(raw: float, lo: float, hi: float) -> float:
    span = hi - lo
    if span == 0:
        return 0.0
    return round(min(1.0, max(0.0, (raw - lo) / span)), 4)


def decode(name: str, raw, kind: str) -> dict | None:
    """One stored Surge value to a set-change. Out-of-range values are dropped."""
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return None
    if kind == "osc":
        idx = int(round(number))
        if idx < 0 or idx >= len(_OSC) or abs(number - idx) > 1e-4:
            return None
        return {"name": name, "norm": _norm(idx, 0, len(_OSC) - 1), "phys": _OSC[idx], "unit": "enum"}
    if kind == "filter":
        idx = int(round(number))
        if idx < 0 or idx >= len(_FILTER) or abs(number - idx) > 1e-4:
            return None
        return {"name": name, "norm": _norm(idx, 0, len(_FILTER) - 1), "phys": _FILTER[idx], "unit": "enum"}
    if kind == "octave":
        idx = int(round(number))
        if idx < -3 or idx > 3 or abs(number - idx) > 1e-4:
            return None
        return {"name": name, "norm": _norm(idx, -3, 3), "phys": idx, "unit": "oct"}
    if kind == "semi":
        if number < -7 or number > 7:
            return None
        return {"name": name, "norm": _norm(number, -7, 7), "phys": _shown(number), "unit": "st"}
    if kind == "fmod":
        if number < -96 or number > 96:
            return None
        return {"name": name, "norm": _norm(number, -96, 96), "phys": _shown(number), "unit": "st"}
    if kind == "hz":
        if number < -60 or number > 70:
            return None
        hz = 440.0 * (2.0 ** (number / 12.0))
        return {"name": name, "norm": _norm(number, -60, 70), "phys": _shown(hz), "unit": "Hz"}
    if kind == "percent":
        if number < 0 or number > 1:
            return None
        return {"name": name, "norm": round(number, 4), "phys": _shown(number * 100.0), "unit": "%"}
    if kind == "seconds":
        if number < -8 or number > 5:
            return None
        return {"name": name, "norm": _norm(number, -8, 5), "phys": _shown(2.0 ** number), "unit": "s"}
    if kind == "db":
        if number < 0 or number > 1:
            return None
        if number == 0:
            db, norm = -192.0, 0.0
        else:
            db = max(-192.0, min(96.0, 18.0 * math.log2(number)))
            norm = round(number, 4)
        return {"name": name, "norm": norm, "phys": _shown(db), "unit": "dB"}
    raise ValueError(kind)


def _group(params: dict, scene: str, fields: tuple[tuple[str, str], ...]) -> list[dict]:
    changes = []
    for suffix, kind in fields:
        key = f"{scene}_{suffix}"
        if key not in params:
            continue
        change = decode(key, params[key], kind)
        if change is not None:
            changes.append(change)
    return changes


def sections(record: dict) -> list[tuple[str, list[dict]]]:
    params = record.get("params") or {}
    groups = [
        ("oscillators", _group(params, "a", _VOICE)),
        ("filter and amp", _group(params, "a", _FILTER_ENV)),
    ]
    if int(record.get("scene_mode") or 0) != 0:
        groups.extend(
            (
                ("scene B oscillators", _group(params, "b", _VOICE)),
                ("scene B filter and amp", _group(params, "b", _FILTER_ENV)),
            )
        )
    return [(title, changes) for title, changes in groups if len(changes) >= 4]


def patches() -> list[dict]:
    """Committed factory extracts. Offline; parsed once per process."""
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    rows = []
    if _ROOT.is_file():
        for line in _ROOT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    _CACHE = rows
    return rows
