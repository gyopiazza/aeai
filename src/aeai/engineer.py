"""Episodes whose engineering numbers come from aeai.dsp curves.

APINAJA/inverse-fx-phase1-effect-order is not used. Its dataset card
license is musdb18, and the rows name copyrighted recordings.

The committed table is the Android Open Source Project equalizer and
preset-reverb parameters (Apache-2.0). Soft-preset gains are dB; the
effect multiplies them by 100 when it stores millibels. The header
stores Q ×100, so 96 is Q 0.96. Episodes use the 60, 230, 3600, and
14000 Hz bands. The 910 Hz band stays in the table; this archetype has
only one low-mid bell. Reverb episodes use decay time and the late
reverb delay. Millibel levels and density are not mix or room size.
engineer_episodes does not download.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from aeai.dsp import (
    DSP_ARCHETYPES,
    build_device,
    change_for,
    norm_to_physical,
    physical_to_norm,
    surface_params,
)

_TABLE = Path(__file__).resolve().parents[2] / "data" / "raw" / "effects" / "aosp_presets.json"
_KINDS = ("relative", "delay", "chain", "ramp", "swell", "step", "table_eq", "table_reverb")
_RELATIVE = (
    ("cut", "down", "parametric_eq", "low_mid_gain"),
    ("open", "up", "delay", "filter_cutoff"),
    ("slow", "up", "compressor", "attack"),
    ("boost", "up", "parametric_eq", "high_shelf_gain"),
)
_DIRECTION = {"cut": "down", "open": "up", "slow": "up", "boost": "up"}
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# Dotted eighth is 0.75 beats. Curve quantization stays inside this relative error.
_DELAY_TOL = 0.02


def _num(value) -> str:
    number = float(value)
    if number == int(number):
        return str(int(number))
    return f"{number:.2f}".rstrip("0").rstrip(".")


def _load_table(cache: Path | None) -> dict | None:
    path = _TABLE if _TABLE.is_file() else (Path(cache) / "aosp_presets.json" if cache else None)
    if path is None or not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text())


def _shell(request, turns, tempo, context, checks):
    return {
        "id": "",
        "source": "engineer",
        "request": request,
        "context": context,
        "turns": turns,
        "meter": [4, 4],
        "tempo": tempo,
        "note_kind": "none",
        "allow_phys": True,
        "preserve_time": False,
        "split_override": None,
        "checks": checks,
    }


def _turn(actions, observations=None):
    return {"actions": actions, "observations": observations or [], "text": ""}


def _inspect(track, device, params):
    return _turn(
        [{"capability": "plugin.params.inspect", "args": {"track": track, "device": device}}],
        [{"type": "params", "params": surface_params(params)}],
    )


def _set(track, device, changes):
    return {
        "capability": "plugin.params.set",
        "args": {"track": track, "device": device, "changes": changes},
    }


def _snap(value, spec):
    lo, hi = spec["scale"]
    return round(min(max(float(value), lo), hi), 2)


def _point(change, beat):
    return {"beat": beat, "norm": change["norm"], "phys": change["phys"]}


def _auto(track, device, change, points):
    return {
        "capability": "plugin.automation.write",
        "args": {"track": track, "device": device, "name": change["name"], "points": points},
    }


def _located(rng):
    return rng.randint(1, 8), rng.randint(0, 3)


def _relative(rng, recipe):
    word, direction, archetype, concept = recipe
    track, device = _located(rng)
    params = build_device(rng, archetype, omit_prob=0)
    name = next(key for key, entry in params.items() if entry["concept"] == concept)
    spec = params[name]["spec"]
    old = norm_to_physical(params[name]["value"], spec)
    if word == "cut":
        target = _snap(old - 3, spec)
        request = "Cut 3 dB on the low mid." if target <= old - 2.5 else "Cut the low mid a bit."
    elif word == "open":
        target = _snap(old * 1.4, spec)
        request = "Open the cutoff a bit."
    elif word == "slow":
        target = _snap(max(old * 1.5, old + 5), spec)
        request = "Slow the compressor attack."
    else:
        target = _snap(old + 2, spec)
        request = "Boost the high shelf a bit."
    if (target - old) * (1 if direction == "up" else -1) <= 0:
        return None
    change = change_for(params, concept, target)
    if change is None:
        return None
    checks = {
        "kind": "relative",
        "word": word,
        "direction": direction,
        "controls": [
            {"archetype": archetype, "concept": concept, "device": device, "param": change["name"]}
        ],
    }
    return _shell(
        request,
        [_inspect(track, device, params), _turn([_set(track, device, [change])])],
        None,
        {"track": track, "device": device},
        checks,
    )


def _delay(rng):
    track, device = _located(rng)
    bpm = rng.choice((96, 100, 110, 120, 128, 140))
    params = build_device(rng, "delay", omit_prob=0)
    # Dotted eighth: 0.75 beats. Snap so the stored phys is what the norm encodes.
    target = round(0.75 * 60000 / bpm, 2)
    changes = []
    controls = []
    for concept, phys in (
        ("delay_time", target),
        ("sync_mode", "Tempo_Sync"),
        ("sync_div", "1/8D"),
    ):
        change = change_for(params, concept, phys)
        if change is None:
            return None
        changes.append(change)
        controls.append(
            {"archetype": "delay", "concept": concept, "device": device, "param": change["name"]}
        )
    return _shell(
        "Dotted eighth delay at this tempo.",
        [_turn([_set(track, device, changes)])],
        bpm,
        {"track": track, "device": device, "prefetch": surface_params(params)},
        {"kind": "delay", "controls": controls},
    )


def _chain(rng):
    track = rng.randint(1, 8)
    bus = rng.randint(1, 4)
    hpf_hz = rng.choice((60, 80, 100, 120))
    ratio = rng.choice((2, 3, 4, 8))
    threshold = rng.choice((-24, -18, -12, -16))
    amount = rng.choice((0.15, 0.2, 0.25, 0.35))
    eq = build_device(rng, "parametric_eq", omit_prob=0)
    comp = build_device(rng, "compressor", omit_prob=0)
    picked = (
        (eq, "parametric_eq", "hpf_freq", hpf_hz, 0),
        (comp, "compressor", "ratio", ratio, 1),
        (comp, "compressor", "threshold", threshold, 1),
    )
    changes = {0: [], 1: []}
    controls = []
    for params, archetype, concept, phys, device in picked:
        change = change_for(params, concept, phys)
        if change is None:
            return None
        changes[device].append(change)
        controls.append(
            {"archetype": archetype, "concept": concept, "device": device, "param": change["name"]}
        )
    request = (
        f"High-pass at {_num(changes[0][0]['phys'])} Hz, then ratio {_num(changes[1][0]['phys'])}, "
        f"threshold {_num(changes[1][1]['phys'])} dB, send {_num(amount)} to the reverb."
    )
    turns = [
        _turn(
            [
                {"capability": "plugin.insert", "args": {"track": track, "role": "eq", "position": 0}},
                {
                    "capability": "plugin.insert",
                    "args": {"track": track, "role": "compressor", "position": 1},
                },
            ]
        ),
        _inspect(track, 0, eq),
        _inspect(track, 1, comp),
        _turn(
            [
                _set(track, 0, changes[0]),
                _set(track, 1, changes[1]),
                {"capability": "track.send", "args": {"track": track, "bus": bus, "amount": amount}},
            ]
        ),
    ]
    return _shell(request, turns, None, {"track": track}, {"kind": "chain", "controls": controls})


def _automation(rng, kind):
    track, device = _located(rng)
    if kind == "ramp":
        archetype, concept = "delay", "filter_cutoff"
        start, end = rng.choice(((500, 4000), (800, 8000), (600, 6000), (1000, 12000)))
        beats = (0, 32)
        values = (start, end)
        shape = "ramp"
    elif kind == "swell":
        archetype, concept = "saturator", "drive"
        low, peak, back = rng.choice(((2, 18, 4), (4, 24, 6), (3, 20, 5), (6, 28, 8)))
        beats = (0, 16, 32)
        values = (low, peak, back)
        shape = "swell"
    else:
        archetype, concept = "compressor", "threshold"
        first, second = rng.choice(((-12, -24), (-8, -20), (-6, -18), (-10, -22)))
        beats = (0, 16, 16, 32)
        values = (first, first, second, second)
        shape = "step"
    params = build_device(rng, archetype, omit_prob=0)
    changes = []
    for value in values:
        change = change_for(params, concept, value)
        if change is None:
            return None
        changes.append(change)
    points = [_point(change, beat) for change, beat in zip(changes, beats)]
    shown = [_num(points[index]["phys"]) for index in ((0, -1) if shape != "swell" else (0, 1, 2))]
    if shape == "ramp":
        request = f"Automate the filter cutoff from {shown[0]} Hz to {shown[1]} Hz across 8 bars."
    elif shape == "swell":
        request = f"Swell the drive from {shown[0]} dB to {shown[1]} dB and back to {shown[2]} dB."
    else:
        request = f"Step the threshold from {shown[0]} dB to {shown[1]} dB."
    checks = {
        "kind": shape,
        "controls": [
            {
                "archetype": archetype,
                "concept": concept,
                "device": device,
                "param": changes[0]["name"],
            }
        ],
    }
    return _shell(
        request,
        [_turn([_auto(track, device, changes[0], points)])],
        None,
        {"track": track, "device": device, "prefetch": surface_params(params)},
        checks,
    )


def _eq_targets(row, table):
    freq = table["eq_hz"]
    gain = row["db"]
    q = table["eq_q"] / 100
    return (
        ("low_shelf_freq", freq[0]),
        ("low_shelf_gain", gain[0]),
        ("low_mid_freq", freq[1]),
        ("low_mid_gain", gain[1]),
        ("low_mid_q", q),
        ("high_mid_freq", freq[3]),
        ("high_mid_gain", gain[3]),
        ("high_mid_q", q),
        ("high_shelf_freq", freq[4]),
        ("high_shelf_gain", gain[4]),
    )


def _reverb_targets(row):
    # decayTime is ms. reverbDelay is the late-reverb onset, the predelay.
    return (
        ("decay_time", row["decay_ms"] / 1000),
        ("predelay", row["reverb_delay_ms"]),
    )


def _table_episode(rng, kind, table):
    track, device = _located(rng)
    if kind == "table_eq":
        row = table["eq"][rng.randrange(len(table["eq"]))]
        archetype, targets, label = "parametric_eq", _eq_targets(row, table), "EQ"
    else:
        row = table["reverb"][rng.randrange(len(table["reverb"]))]
        archetype, targets, label = "reverb", _reverb_targets(row), "reverb"
    params = build_device(rng, archetype, omit_prob=0)
    changes = []
    controls = []
    for concept, phys in targets:
        change = change_for(params, concept, phys)
        if change is None:
            return None
        changes.append(change)
        controls.append(
            {"archetype": archetype, "concept": concept, "device": device, "param": change["name"]}
        )
    bits = [
        f"{concept.replace('_', ' ')} {_num(change['phys'])} {change['unit']}"
        for (concept, _), change in zip(targets, changes)
    ]
    request = f"AOSP {row['name']} {label}. " + ", ".join(bits) + "."
    return _shell(
        request,
        [_turn([_set(track, device, changes)])],
        None,
        {"track": track, "device": device, "prefetch": surface_params(params)},
        {"kind": kind, "preset": row["name"], "controls": controls},
    )


def _actions(episode):
    for turn in episode["turns"]:
        for action in turn.get("actions") or []:
            yield action


def _find_change(episode, control):
    for action in _actions(episode):
        if action["capability"] != "plugin.params.set":
            continue
        args = action["args"]
        if int(args["device"]) != int(control["device"]):
            continue
        for change in args["changes"]:
            if change["name"] == control["param"]:
                return change
    return None


def _norm_matches(phys, norm, spec) -> bool:
    if spec["curve"] == "stepped":
        return abs(norm - round(physical_to_norm(phys, spec), 4)) < 1e-9
    return abs(norm - round(physical_to_norm(float(phys), spec), 4)) < 1e-9


def _request_has(text, value) -> bool:
    for token in _NUMBER.findall(text):
        if abs(float(token) - float(value)) < 1e-4:
            return True
    return False


def check_engineer_episode(episode) -> None:
    assert episode["id"].startswith("eng-")
    assert episode["source"] == "engineer"
    assert episode["meter"] == [4, 4]
    assert episode["note_kind"] == "none"
    assert episode["allow_phys"] is True
    assert episode["preserve_time"] is False
    assert episode["split_override"] is None
    kind = episode["checks"]["kind"]
    assert episode["tempo"] is None or kind == "delay"
    for control in episode["checks"]["controls"]:
        spec = DSP_ARCHETYPES[control["archetype"]][control["concept"]]
        if kind in ("ramp", "swell", "step"):
            action = next(item for item in _actions(episode) if item["capability"] == "plugin.automation.write")
            assert action["args"]["name"] == control["param"]
            points = action["args"]["points"]
            for point in points:
                assert _norm_matches(point["phys"], point["norm"], spec)
            if kind == "ramp":
                assert [point["beat"] for point in points] == [0, 32]
                assert _request_has(episode["request"], points[0]["phys"])
                assert _request_has(episode["request"], points[1]["phys"])
            elif kind == "swell":
                assert [point["beat"] for point in points] == [0, 16, 32]
                assert points[1]["phys"] > points[0]["phys"]
                assert points[1]["phys"] > points[2]["phys"]
            else:
                assert points[0]["phys"] == points[1]["phys"]
                assert points[2]["phys"] == points[3]["phys"]
                assert points[0]["phys"] != points[2]["phys"]
            continue
        change = _find_change(episode, control)
        assert change is not None
        assert change["unit"] == spec["unit"]
        assert _norm_matches(change["phys"], change["norm"], spec)
        if kind == "delay" and control["concept"] == "delay_time":
            target = 0.75 * 60000 / episode["tempo"]
            decoded = norm_to_physical(change["norm"], spec)
            assert abs(decoded - target) / target < _DELAY_TOL
        if kind == "relative" and control["concept"]:
            word = episode["checks"]["word"]
            assert word in episode["request"].lower()
            assert _DIRECTION[word] == episode["checks"]["direction"]
            observed = None
            for index, turn in enumerate(episode["turns"]):
                for action in turn.get("actions") or []:
                    if action["capability"] != "plugin.params.inspect":
                        continue
                    observed = turn["observations"][0]["params"][change["name"]]["value"]
                    assert 0 <= observed <= 1
                    later = any(
                        later_action["capability"] == "plugin.params.set"
                        for later_turn in episode["turns"][index + 1 :]
                        for later_action in later_turn.get("actions") or []
                    )
                    assert later
            assert observed is not None
            old = norm_to_physical(observed, spec)
            sign = 1 if episode["checks"]["direction"] == "up" else -1
            assert (float(change["phys"]) - old) * sign > 0
    if kind == "chain":
        roles = [
            action["args"]["role"]
            for action in _actions(episode)
            if action["capability"] == "plugin.insert"
        ]
        assert roles == ["eq", "compressor"]
        sends = [action for action in _actions(episode) if action["capability"] == "track.send"]
        assert len(sends) == 1
        pool = [float(change["phys"]) for control in episode["checks"]["controls"] if (change := _find_change(episode, control)) and not isinstance(change["phys"], str)]
        pool.append(float(sends[0]["args"]["amount"]))
        for token in _NUMBER.findall(episode["request"]):
            assert any(abs(float(token) - value) < 1e-4 for value in pool)
    if kind in ("table_eq", "table_reverb"):
        table = _load_table(None)
        assert table is not None
        preset = episode["checks"]["preset"]
        assert preset in episode["request"]
        if kind == "table_eq":
            row = next(item for item in table["eq"] if item["name"] == preset)
            expected = dict(_eq_targets(row, table))
        else:
            row = next(item for item in table["reverb"] if item["name"] == preset)
            expected = dict(_reverb_targets(row))
        for control in episode["checks"]["controls"]:
            change = _find_change(episode, control)
            assert abs(float(change["phys"]) - round(float(expected[control["concept"]]), 2)) < 1e-6
        pool = [float(_find_change(episode, control)["phys"]) for control in episode["checks"]["controls"]]
        for token in _NUMBER.findall(episode["request"]):
            assert any(abs(float(token) - value) < 1e-4 for value in pool)


def _build(rng, kind, table, relative_index):
    if kind == "relative":
        return _relative(rng, _RELATIVE[relative_index % len(_RELATIVE)])
    if kind == "delay":
        return _delay(rng)
    if kind == "chain":
        return _chain(rng)
    if kind in ("ramp", "swell", "step"):
        return _automation(rng, kind)
    if table is None:
        return _relative(rng, _RELATIVE[relative_index % len(_RELATIVE)])
    return _table_episode(rng, kind, table)


def engineer_episodes(rng: random.Random, count: int, cache: Path | None = None) -> list[dict]:
    table = _load_table(cache)
    kinds = [kind for kind in _KINDS if table is not None or not kind.startswith("table")]
    episodes = []
    relative_index = 0
    while len(episodes) < count:
        kind = kinds[len(episodes) % len(kinds)]
        episode = _build(rng, kind, table, relative_index)
        if episode is None:
            continue
        if kind == "relative" or (table is None and kind.startswith("table")):
            relative_index += 1
        episode["id"] = f"eng-{len(episodes):04d}"
        check_engineer_episode(episode)
        episodes.append(episode)
    return episodes
