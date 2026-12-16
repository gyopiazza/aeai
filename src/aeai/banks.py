"""Helm factory patches as plugin parameter changes.

Files in data/raw/helm are CC BY 4.0 presets from
https://github.com/mtytel/helm (one credit line each in CREDITS.txt).
Ranges are ValueDetails in helm's helm_common.cpp. norm is
(value - min) / (max - min), matching ValueBridge::convertToPluginValue.
phys is the slider text: skew, then invert, then display_multiply
(SynthSlider::getTextFromValue). Settings with no unit and no string
table are skipped.
"""

from __future__ import annotations

import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "helm"

_WAV_OSC = (
    "sin", "triangle", "square", "saw up", "saw down", "3 step", "4 step",
    "8 step", "3 pyramid", "5 pyramid", "9 pyramid",
)
_WAV_LFO = _WAV_OSC + ("sample and hold", "sample and glide")
_SYNC = ("Seconds", "Tempo", "Tempo Dotted", "Tempo Triplets")
_TEMPO = (
    "32/1", "16/1", "8/1", "4/1", "2/1", "1/1", "1/2", "1/4", "1/8", "1/16", "1/32", "1/64",
)
_RETRIG = ("Free", "Retrigger", "Sync to Playhead")
_OFF_ON = ("off", "on")
_DIST = ("Soft Clip", "Hard Clip", "Linear Fold", "Sine Fold")
_ARP = ("up", "down", "up-down", "as played", "random")
_STYLE = ("12dB", "24dB", "Shelf")
_SHELF = ("low shelf", "band shelf", "high shelf")
_FTYPE = ("low pass", "high pass", "band pass", "low shelf", "high shelf", "band shelf", "all pass")

# name -> (lo, hi, skew, invert, mul, unit, labels)
def _n(lo, hi, skew="linear", invert=False, mul=1.0, unit="", labels=None):
    return (lo, hi, skew, invert, mul, unit, labels)


_SPECS = {
    "amp_attack": _n(0, 4, "quadratic", unit="secs"),
    "amp_decay": _n(0, 4, "quadratic", unit="secs"),
    "amp_release": _n(0, 4, "quadratic", unit="secs"),
    "fil_attack": _n(0, 4, "quadratic", unit="secs"),
    "fil_decay": _n(0, 4, "quadratic", unit="secs"),
    "fil_release": _n(0, 4, "quadratic", unit="secs"),
    "mod_attack": _n(0, 4, "quadratic", unit="secs"),
    "mod_decay": _n(0, 4, "quadratic", unit="secs"),
    "mod_release": _n(0, 4, "quadratic", unit="secs"),
    "arp_frequency": _n(-1, 4, "exponential", True, unit="secs"),
    "delay_frequency": _n(-2, 5, "exponential", True, unit="secs"),
    "mono_lfo_1_frequency": _n(-7, 6, "exponential", True, unit="secs"),
    "mono_lfo_2_frequency": _n(-7, 6, "exponential", True, unit="secs"),
    "poly_lfo_frequency": _n(-7, 6, "exponential", True, unit="secs"),
    "step_frequency": _n(-5, 6, "exponential", True, unit="secs"),
    "stutter_frequency": _n(0, 7, "exponential", True, unit="secs"),
    "stutter_resample_frequency": _n(-7, 4, "exponential", True, unit="secs"),
    "portamento": _n(-9, -1, "exponential", mul=12, unit="s/oct"),
    "cutoff": _n(28, 127, unit="semitones"),
    "fil_env_depth": _n(-128, 128, unit="semitones"),
    "osc_1_transpose": _n(-48, 48, unit="semitones"),
    "osc_2_transpose": _n(-48, 48, unit="semitones"),
    "osc_feedback_transpose": _n(-24, 24, unit="semitones"),
    "pitch_bend_range": _n(0, 48, unit="semitones"),
    "osc_1_tune": _n(-1, 1, mul=100, unit="cents"),
    "osc_2_tune": _n(-1, 1, mul=100, unit="cents"),
    "osc_feedback_tune": _n(-1, 1, mul=100, unit="cents"),
    "osc_1_unison_detune": _n(0, 100, unit="cents"),
    "osc_2_unison_detune": _n(0, 100, unit="cents"),
    "cross_modulation": _n(0, 0.5, mul=200, unit="%"),
    "arp_gate": _n(0, 1, mul=100, unit="%"),
    "delay_dry_wet": _n(0, 1, mul=100, unit="%"),
    "delay_feedback": _n(-1, 1, mul=100, unit="%"),
    "keytrack": _n(-1, 1, mul=100, unit="%"),
    "osc_feedback_amount": _n(-1, 1, mul=100, unit="%"),
    "resonance": _n(0, 1, mul=100, unit="%"),
    "reverb_dry_wet": _n(0, 1, mul=100, unit="%"),
    "reverb_feedback": _n(0.8, 1, mul=100, unit="%"),
    "stutter_softness": _n(0, 1, mul=100, unit="%"),
    "sub_shuffle": _n(0, 1, mul=100, unit="%"),
    "velocity_track": _n(-1, 1, mul=100, unit="%"),
    "distortion_drive": _n(-30, 30, unit="dB"),
    "filter_drive": _n(-12, 20, unit="dB"),
    "filter_saturation": _n(-60, 60, unit="dB"),
    "arp_octaves": _n(1, 4, unit="octaves"),
    "osc_1_unison_voices": _n(1, 15, unit="v"),
    "osc_2_unison_voices": _n(1, 15, unit="v"),
    "polyphony": _n(1, 32, unit="voices"),
    "osc_1_waveform": _n(0, 10, labels=_WAV_OSC),
    "osc_2_waveform": _n(0, 10, labels=_WAV_OSC),
    "sub_waveform": _n(0, 10, labels=_WAV_OSC),
    "mono_lfo_1_waveform": _n(0, 12, labels=_WAV_LFO),
    "mono_lfo_2_waveform": _n(0, 12, labels=_WAV_LFO),
    "poly_lfo_waveform": _n(0, 12, labels=_WAV_LFO),
    "filter_style": _n(0, 2, labels=_STYLE),
    "filter_shelf": _n(0, 2, labels=_SHELF),
    "filter_type": _n(0, 6, labels=_FTYPE),
    "arp_pattern": _n(0, 4, labels=_ARP),
    "distortion_type": _n(0, 3, labels=_DIST),
    "arp_sync": _n(0, 3, labels=_SYNC),
    "delay_sync": _n(0, 3, labels=_SYNC),
    "mono_lfo_1_sync": _n(0, 3, labels=_SYNC),
    "mono_lfo_2_sync": _n(0, 3, labels=_SYNC),
    "poly_lfo_sync": _n(0, 3, labels=_SYNC),
    "step_sequencer_sync": _n(0, 3, labels=_SYNC),
    "stutter_sync": _n(0, 3, labels=_SYNC),
    "stutter_resample_sync": _n(0, 3, labels=_SYNC),
    "arp_tempo": _n(0, 11, labels=_TEMPO),
    "delay_tempo": _n(0, 11, labels=_TEMPO),
    "mono_lfo_1_tempo": _n(0, 11, labels=_TEMPO),
    "mono_lfo_2_tempo": _n(0, 11, labels=_TEMPO),
    "poly_lfo_tempo": _n(0, 11, labels=_TEMPO),
    "step_sequencer_tempo": _n(0, 11, labels=_TEMPO),
    "stutter_tempo": _n(6, 11, labels=_TEMPO),
    "stutter_resample_tempo": _n(0, 11, labels=_TEMPO),
    "mono_lfo_1_retrigger": _n(0, 2, labels=_RETRIG),
    "mono_lfo_2_retrigger": _n(0, 2, labels=_RETRIG),
    "step_sequencer_retrigger": _n(0, 2, labels=_RETRIG),
    "arp_on": _n(0, 1, labels=_OFF_ON),
    "delay_on": _n(0, 1, labels=_OFF_ON),
    "distortion_on": _n(0, 1, labels=_OFF_ON),
    "filter_on": _n(0, 1, labels=_OFF_ON),
    "formant_on": _n(0, 1, labels=_OFF_ON),
    "legato": _n(0, 1, labels=_OFF_ON),
    "reverb_on": _n(0, 1, labels=_OFF_ON),
    "stutter_on": _n(0, 1, labels=_OFF_ON),
    "sub_octave": _n(0, 1, labels=_OFF_ON),
    "unison_1_harmonize": _n(0, 1, labels=_OFF_ON),
    "unison_2_harmonize": _n(0, 1, labels=_OFF_ON),
}

_CACHE: list[dict] | None = None


def _change(name: str, raw) -> dict | None:
    spec = _SPECS.get(name)
    if spec is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    lo, hi, skew, invert, mul, unit, labels = spec
    value = float(raw)
    if value < lo - 1e-4 or value > hi + 1e-4:
        return None
    value = min(max(value, lo), hi)
    span = hi - lo
    norm = 0.0 if span == 0 else (value - lo) / span
    norm = round(min(1.0, max(0.0, norm)), 4)
    if labels is not None:
        idx = int(round(value))
        if idx < 0 or idx >= len(labels):
            return None
        return {"name": name, "norm": norm, "phys": labels[idx], "unit": "enum"}
    shown = value
    if skew == "quadratic":
        shown = value * value
    elif skew == "exponential":
        shown = 2.0 ** value
    if invert:
        shown = 1.0 / shown
    shown *= mul
    phys = int(round(shown)) if abs(shown - round(shown)) < 1e-6 else round(shown, 4)
    return {"name": name, "norm": norm, "phys": phys, "unit": unit}


def changes_for(path: Path) -> list[dict]:
    settings = json.loads(path.read_text(encoding="utf-8")).get("settings") or {}
    return [change for name, raw in settings.items() if (change := _change(name, raw))]


# Controls that define a patch. A full Helm file is ~87 settings, which does not
# fit the training length, so an episode sets one of these groups.
SECTIONS = (
    (
        "oscillators",
        (
            "osc_1_waveform",
            "osc_2_waveform",
            "sub_waveform",
            "osc_1_transpose",
            "osc_2_transpose",
            "osc_1_tune",
            "osc_2_tune",
            "osc_1_unison_voices",
            "osc_1_unison_detune",
            "osc_2_unison_voices",
            "osc_2_unison_detune",
            "cross_modulation",
        ),
    ),
    (
        "filter",
        (
            "filter_on",
            "filter_type",
            "filter_style",
            "cutoff",
            "resonance",
            "fil_env_depth",
            "fil_attack",
            "fil_decay",
            "fil_release",
            "filter_drive",
            "keytrack",
            "velocity_track",
        ),
    ),
    (
        "amp and effects",
        (
            "amp_attack",
            "amp_decay",
            "amp_release",
            "distortion_on",
            "distortion_type",
            "distortion_drive",
            "delay_on",
            "delay_dry_wet",
            "delay_feedback",
            "reverb_on",
            "reverb_dry_wet",
            "reverb_feedback",
        ),
    ),
)

# The original single slice. Plugin episodes still use it; bank episodes use SECTIONS.
FOCUS = (
    "osc_1_waveform",
    "osc_2_waveform",
    "osc_1_transpose",
    "osc_2_transpose",
    "osc_1_unison_voices",
    "osc_1_unison_detune",
    "cutoff",
    "resonance",
    "filter_type",
    "fil_env_depth",
    "amp_attack",
    "amp_decay",
    "amp_release",
    "distortion_drive",
    "delay_dry_wet",
    "reverb_dry_wet",
)


def section_changes(changes: list[dict], names: tuple[str, ...], limit: int = 12) -> list[dict]:
    by_name = {change["name"]: change for change in changes}
    picked = [by_name[name] for name in names if name in by_name]
    return picked[:limit]


def focus_changes(changes: list[dict], limit: int = 12) -> list[dict]:
    return section_changes(changes, FOCUS, limit)


def patches() -> list[dict]:
    """Sorted committed patches. Offline; parsed once per process."""
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    rows = []
    for path in sorted(_ROOT.rglob("*.helm")):
        data = json.loads(path.read_text(encoding="utf-8"))
        changes = [change for name, raw in (data.get("settings") or {}).items() if (change := _change(name, raw))]
        if not changes:
            continue
        rows.append({
            "path": path,
            "folder": path.parent.name,
            "name": path.stem,
            "patch_name": data.get("patch_name") or path.stem,
            "author": data.get("author") or "",
            "changes": changes,
        })
    _CACHE = rows
    return rows
