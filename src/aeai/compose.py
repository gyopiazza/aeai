"""Mix-and-match plugin episodes.

Each word owns a disjoint set of controls and a legal range. A prompt names
the words and never the numbers. The tool call is the union of those
controls, with values drawn from the ranges and encoded by physical_to_norm.

A held-out cell is one full combination. Those episodes use split_override
"holdout", so the exact mix is absent from train while each word still
appears with other partners.
"""

from __future__ import annotations

import itertools
import random
import re

from aeai.dsp import DSP_ARCHETYPES, build_device, change_for, physical_to_norm, surface_params

_DIGIT = re.compile(r"\d")


def _span(rule) -> bool:
    return (
        isinstance(rule, tuple)
        and len(rule) == 2
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in rule)
    )


def _choices(rule) -> tuple:
    if isinstance(rule, str):
        return (rule,)
    return tuple(rule)


# factor order is the order of words in checks["words"].
_FAMILIES = (
    {
        "archetype": "subtractive_synth",
        "noun": "synth",
        "weight": 2,
        "prompts": (
            "Make this a {0} {1} synth with a {2} tone.",
            "Program a {2} {0} {1} synth.",
            "I want a {1} synth, {0} envelope, {2} color.",
        ),
        "factors": (
            {
                "pluck": {"amp_attack": (1.0, 15.0), "amp_decay": (100.0, 280.0), "amp_sustain": (0.0, 8.0), "amp_release": (40.0, 140.0)},
                "stab": {"amp_attack": (1.0, 12.0), "amp_decay": (35.0, 80.0), "amp_sustain": (45.0, 70.0), "amp_release": (25.0, 80.0)},
                "pad": {"amp_attack": (600.0, 1400.0), "amp_decay": (250.0, 600.0), "amp_sustain": (70.0, 88.0), "amp_release": (1000.0, 2400.0)},
                "swell": {"amp_attack": (1600.0, 2800.0), "amp_decay": (400.0, 900.0), "amp_sustain": (78.0, 95.0), "amp_release": (1800.0, 4000.0)},
            },
            {
                "sub": {"osc2_semi": (-24.0, -18.0), "cutoff": (40.0, 80.0)},
                "bass": {"osc2_semi": (-12.0, -7.0), "cutoff": (110.0, 200.0)},
                "tenor": {"osc2_semi": (-5.0, -1.0), "cutoff": (350.0, 700.0)},
                "lead": {"osc2_semi": (7.0, 12.0), "cutoff": (2500.0, 6000.0)},
            },
            {
                "warm": {"osc1_wave": ("Sine", "Triangle"), "resonance": (2.0, 12.0), "unison_detune": (0.0, 6.0)},
                "bright": {"osc1_wave": "Saw", "resonance": (28.0, 45.0), "unison_detune": (18.0, 30.0)},
                "hollow": {"osc1_wave": "Square", "resonance": (14.0, 24.0), "unison_detune": (8.0, 16.0)},
                "fat": {"osc1_wave": "Saw", "resonance": (48.0, 70.0), "unison_detune": (35.0, 70.0)},
            },
        ),
        "holdout": (
            ("pluck", "bass", "warm"),
            ("pluck", "lead", "bright"),
            ("pad", "sub", "hollow"),
            ("swell", "tenor", "fat"),
            ("stab", "bass", "bright"),
            ("pad", "lead", "warm"),
            ("swell", "bass", "hollow"),
            ("pluck", "tenor", "fat"),
        ),
    },
    {
        "archetype": "parametric_eq",
        "noun": "equalizer",
        "weight": 1,
        "prompts": (
            "Shape this equalizer with a {0} low end, {1} mids, and a {2} top.",
            "EQ this equalizer {0}, {1}, and {2}.",
            "Set the equalizer to a {0} body, {1} presence, and a {2} shelf.",
        ),
        "factors": (
            {
                "scooped": {"low_shelf_freq": (80.0, 160.0), "low_shelf_gain": (-8.0, -3.0)},
                "neutral": {"low_shelf_freq": (90.0, 180.0), "low_shelf_gain": (-0.5, 0.5)},
                "thick": {"low_shelf_freq": (70.0, 140.0), "low_shelf_gain": (3.0, 7.0)},
            },
            {
                "recessed": {"high_mid_freq": (2000.0, 3200.0), "high_mid_gain": (-7.0, -2.5), "high_mid_q": (1.6, 3.0)},
                "plain": {"high_mid_freq": (2200.0, 4000.0), "high_mid_gain": (-0.5, 0.5), "high_mid_q": (0.7, 1.1)},
                "forward": {"high_mid_freq": (2800.0, 5000.0), "high_mid_gain": (2.5, 6.0), "high_mid_q": (0.7, 1.4)},
            },
            {
                "darkened": {"high_shelf_freq": (8000.0, 12000.0), "high_shelf_gain": (-7.0, -2.5)},
                "even": {"high_shelf_freq": (8000.0, 12000.0), "high_shelf_gain": (-0.5, 0.5)},
                "airy": {"high_shelf_freq": (9000.0, 14000.0), "high_shelf_gain": (2.5, 6.0)},
            },
        ),
        "holdout": (
            ("thick", "forward", "airy"),
            ("scooped", "recessed", "darkened"),
            ("thick", "recessed", "even"),
            ("scooped", "forward", "airy"),
        ),
    },
    {
        "archetype": "compressor",
        "noun": "compressor",
        "weight": 1,
        "prompts": (
            "Make this a {0} compressor, {1} timing, {2} blend.",
            "Set this compressor {0}, with {1} timing and a {2} blend.",
            "I want a {0} compressor, a {1} attack, and a {2} blend.",
        ),
        "factors": (
            {
                "gentle": {"threshold": (-14.0, -8.0), "ratio": (1.4, 2.2)},
                "firm": {"threshold": (-22.0, -16.0), "ratio": (3.0, 4.5)},
                "heavy": {"threshold": (-36.0, -26.0), "ratio": (8.0, 14.0)},
            },
            {
                "punchy": {"attack": (18.0, 45.0), "release": (50.0, 100.0)},
                "smooth": {"attack": (6.0, 14.0), "release": (180.0, 400.0)},
                "clamping": {"attack": (0.2, 2.5), "release": (20.0, 45.0)},
            },
            {
                "parallel": {"knee": (6.0, 14.0), "mix": (20.0, 45.0)},
                "glued": {"knee": (2.0, 5.0), "mix": (70.0, 90.0)},
                "serial": {"knee": (0.0, 1.5), "mix": (96.0, 100.0)},
            },
        ),
        "holdout": (
            ("heavy", "punchy", "serial"),
            ("gentle", "smooth", "parallel"),
            ("firm", "clamping", "glued"),
            ("heavy", "smooth", "parallel"),
        ),
    },
    {
        "archetype": "limiter",
        "noun": "limiter",
        "weight": 1,
        "prompts": (
            "Make this a {0} limiter with a {1} ceiling and a {2} release.",
            "Set this limiter {0}, ceiling {1}, release {2}.",
            "I want the limiter {0} on the input, {1} on the ceiling, {2} on the recovery.",
        ),
        "factors": (
            {
                "kissing": {"threshold": (-3.0, -1.0)},
                "driving": {"threshold": (-8.0, -5.0)},
                "slamming": {"threshold": (-16.0, -10.0)},
            },
            {
                "guarded": {"ceiling": (-6.0, -3.0)},
                "standard": {"ceiling": (-1.5, -0.8)},
                "hot": {"ceiling": (-0.3, 0.0)},
            },
            {
                "snappy": {"release": (5.0, 30.0)},
                "settled": {"release": (60.0, 140.0)},
                "lazy": {"release": (200.0, 450.0)},
            },
        ),
        "holdout": (
            ("slamming", "hot", "snappy"),
            ("kissing", "guarded", "lazy"),
            ("driving", "standard", "settled"),
        ),
    },
    {
        "archetype": "delay",
        "noun": "delay",
        "weight": 1,
        "prompts": (
            "Make this a {0} delay with {1} repeats and a {2} tone.",
            "Set this delay {0}, feedback {1}, tone {2}.",
            "I want a {0} delay, {1} regeneration, {2} color.",
        ),
        "factors": (
            {
                "slap": {"sync_mode": "Free_ms", "delay_time": (40.0, 110.0)},
                "eighth": {"sync_mode": "Tempo_Sync", "sync_div": "1/8"},
                "dotted": {"sync_mode": "Tempo_Sync", "sync_div": "1/8D"},
                "quarter": {"sync_mode": "Tempo_Sync", "sync_div": "1/4"},
            },
            {
                "sparse": {"feedback": (5.0, 15.0)},
                "blooming": {"feedback": (25.0, 40.0)},
                "dense": {"feedback": (55.0, 75.0)},
            },
            {
                "muffled": {"filter_cutoff": (500.0, 1200.0), "mix": (12.0, 25.0)},
                "crisp": {"filter_cutoff": (4000.0, 9000.0), "mix": (18.0, 35.0)},
                "drenched": {"filter_cutoff": (1500.0, 4000.0), "mix": (45.0, 65.0)},
            },
        ),
        "holdout": (
            ("dotted", "blooming", "muffled"),
            ("slap", "sparse", "crisp"),
            ("quarter", "dense", "drenched"),
            ("eighth", "blooming", "crisp"),
        ),
    },
    {
        "archetype": "reverb",
        "noun": "reverb",
        "weight": 1,
        "prompts": (
            "Make this a {0} reverb, {1} predelay, {2} tone.",
            "I want a {0} reverb, a {1} onset, and a {2} tail.",
            "Set the reverb {0}, {1}, and {2}.",
        ),
        "factors": (
            {
                "tight": {"decay_time": (0.3, 0.7), "room_size": (10.0, 30.0)},
                "chamber": {"decay_time": (1.0, 1.8), "room_size": (35.0, 55.0)},
                "hall": {"decay_time": (2.5, 5.5), "room_size": (60.0, 90.0)},
            },
            {
                "flush": {"predelay": (0.0, 12.0)},
                "detached": {"predelay": (25.0, 50.0)},
                "distant": {"predelay": (70.0, 140.0)},
            },
            {
                "dusky": {"damping": (1500.0, 3000.0), "low_cut": (40.0, 80.0), "mix": (15.0, 30.0)},
                "balanced": {"damping": (6000.0, 10000.0), "low_cut": (80.0, 140.0), "mix": (18.0, 35.0)},
                "sparkling": {"damping": (12000.0, 18000.0), "low_cut": (150.0, 280.0), "mix": (22.0, 40.0)},
            },
        ),
        "holdout": (
            ("hall", "distant", "sparkling"),
            ("tight", "flush", "dusky"),
            ("chamber", "detached", "balanced"),
        ),
    },
    {
        "archetype": "saturator",
        "noun": "saturator",
        "weight": 1,
        "prompts": (
            "Make this a {0} {1} saturator with a {2} level.",
            "Set this saturator {0}, curve {1}, output {2}.",
            "I want {0} drive on the saturator, the {1} curve, and a {2} output.",
        ),
        "factors": (
            {
                "tickle": {"drive": (1.0, 4.0)},
                "pushed": {"drive": (6.0, 12.0)},
                "cooked": {"drive": (16.0, 28.0)},
            },
            {
                "tape": {"curve_type": "Tape"},
                "tube": {"curve_type": "Tube"},
                "soft": {"curve_type": "SoftClip"},
                "hard": {"curve_type": "HardClip"},
            },
            {
                "tucked": {"output_gain": (-6.0, -2.0), "mix": (20.0, 40.0)},
                "matched": {"output_gain": (-1.0, 1.0), "mix": (45.0, 70.0)},
                "proud": {"output_gain": (2.0, 6.0), "mix": (75.0, 100.0)},
            },
        ),
        "holdout": (
            ("cooked", "tape", "proud"),
            ("tickle", "tube", "tucked"),
            ("pushed", "soft", "matched"),
            ("cooked", "hard", "tucked"),
        ),
    },
)

_HOLDOUT = {
    (family["archetype"], cell)
    for family in _FAMILIES
    for cell in family["holdout"]
}


def _word(text: str, word: str) -> bool:
    return re.search(rf"(?<![A-Za-z]){re.escape(word)}(?![A-Za-z])", text, re.I) is not None


def _draw(rng: random.Random, spec: dict, rule):
    if spec["curve"] == "stepped":
        choice = rng.choice(_choices(rule))
        if choice not in spec["scale"]:
            raise ValueError(choice)
        return choice
    lo, hi = rule
    slo, shi = spec["scale"]
    lo = max(float(lo), float(slo))
    hi = min(float(hi), float(shi))
    shown = round(rng.uniform(lo, hi), 2)
    if shown < lo:
        shown = round(lo, 2)
    if shown > hi:
        shown = round(hi, 2)
    return shown


def _prompt(family: dict, words: tuple[str, ...], rng: random.Random, template: str | None) -> str:
    chosen = template if template is not None else rng.choice(family["prompts"])
    return chosen.format(*words)


def _cells(family: dict, held: bool) -> list[tuple[str, ...]]:
    lists = [list(factor) for factor in family["factors"]]
    cells = []
    for combo in itertools.product(*lists):
        key = (family["archetype"], combo)
        if (key in _HOLDOUT) == held:
            cells.append(combo)
    return cells


def _episode(track, device, request, changes, params, checks, split_override):
    surface = surface_params(params)
    return {
        "id": "",
        "source": "compose",
        "request": request,
        "context": {"track": track, "device": device},
        "turns": [
            {
                "actions": [{"capability": "plugin.params.inspect", "args": {"track": track, "device": device}}],
                "observations": [{"type": "params", "params": surface}],
                "text": "",
            },
            {
                "actions": [{
                    "capability": "plugin.params.set",
                    "args": {"track": track, "device": device, "changes": changes},
                }],
                "observations": [],
                "text": "",
            },
        ],
        "meter": [4, 4],
        "tempo": None,
        "note_kind": "none",
        "allow_phys": True,
        "preserve_time": False,
        "split_override": split_override,
        "checks": checks,
    }


def _build(rng: random.Random, family: dict, words: tuple[str, ...], split_override, template=None):
    params = build_device(rng, family["archetype"], omit_prob=0.0)
    changes = []
    factors = []
    owned = set()
    for index, word in enumerate(words):
        rules = family["factors"][index][word]
        controls = []
        for concept, rule in rules.items():
            if concept in owned:
                raise ValueError(concept)
            owned.add(concept)
            spec = DSP_ARCHETYPES[family["archetype"]][concept]
            phys = _draw(rng, spec, rule)
            change = change_for(params, concept, phys)
            if change is None:
                return None
            changes.append(change)
            control = {"concept": concept, "param": change["name"]}
            if spec["curve"] == "stepped":
                control["choices"] = list(_choices(rule))
            else:
                control["lo"], control["hi"] = rule
            controls.append(control)
        factors.append({"word": word, "controls": controls})
    track, device = rng.randint(1, 8), rng.randint(0, 3)
    checks = {"archetype": family["archetype"], "words": list(words), "factors": factors}
    return _episode(track, device, _prompt(family, words, rng, template), changes, params, checks, split_override)


def _bag(families) -> list[dict]:
    bag = []
    for family in families:
        bag.extend([family] * family["weight"])
    return bag


def compose_episodes(rng: random.Random, count: int) -> list[dict]:
    """`count` train-pool episodes, then every held-out wording.

    Train-pool rows use the hash split. Held-out combinations are appended
    with split_override "holdout" and never enter train. `count` <= 0 yields
    nothing, including the held-out catalog.
    """
    if count <= 0:
        return []
    episodes = []
    bag = _bag(_FAMILIES)
    pools = {family["archetype"]: _cells(family, held=False) for family in _FAMILIES}
    for index in range(count):
        family = bag[index % len(bag)]
        words = rng.choice(pools[family["archetype"]])
        episode = _build(rng, family, words, None)
        if episode is None:
            raise RuntimeError(f"{family['archetype']} {words}")
        episode["id"] = f"compose-{index:05d}"
        episodes.append(episode)
    held_index = 0
    for family in _FAMILIES:
        for words in family["holdout"]:
            for template in family["prompts"]:
                episode = _build(rng, family, words, "holdout", template)
                if episode is None:
                    raise RuntimeError(f"{family['archetype']} {words}")
                episode["id"] = f"compose-h-{held_index:05d}"
                episodes.append(episode)
                held_index += 1
    return episodes


def _changes(episode):
    found = []
    for turn in episode["turns"]:
        for action in turn.get("actions") or []:
            if action["capability"] == "plugin.params.set":
                found.extend(action["args"]["changes"])
    return found


def _norm_matches(phys, norm, spec) -> bool:
    if spec["curve"] == "stepped":
        return abs(norm - round(physical_to_norm(phys, spec), 4)) < 1e-9
    return abs(norm - round(physical_to_norm(float(phys), spec), 4)) < 1e-9


def check_compose_episode(episode) -> None:
    assert episode["source"] == "compose"
    assert episode["id"].startswith("compose-")
    assert episode["note_kind"] == "none"
    assert episode["allow_phys"] is True
    assert episode["meter"] == [4, 4]
    assert episode["tempo"] is None
    words = tuple(episode["checks"]["words"])
    archetype = episode["checks"]["archetype"]
    assert len(words) == len(episode["checks"]["factors"])
    held = (archetype, words) in _HOLDOUT
    if held:
        assert episode["split_override"] == "holdout"
        assert episode["id"].startswith("compose-h-")
    else:
        assert episode["split_override"] is None
        assert episode["id"].startswith("compose-")
        assert not episode["id"].startswith("compose-h-")
    request = episode["request"]
    assert _DIGIT.search(request) is None
    noun = next(family["noun"] for family in _FAMILIES if family["archetype"] == archetype)
    assert _word(request, noun)
    for word in words:
        assert _word(request, word)
    written = {change["name"]: change for change in _changes(episode)}
    expected = set()
    for factor in episode["checks"]["factors"]:
        assert factor["word"] in words
        for control in factor["controls"]:
            assert control["param"] not in expected
            expected.add(control["param"])
            change = written[control["param"]]
            spec = DSP_ARCHETYPES[archetype][control["concept"]]
            assert change["unit"] == spec["unit"]
            assert _norm_matches(change["phys"], change["norm"], spec)
            if "choices" in control:
                assert change["phys"] in control["choices"]
            else:
                assert control["lo"] - 1e-6 <= float(change["phys"]) <= control["hi"] + 1e-6
    assert set(written) == expected
    inspects = [
        action
        for turn in episode["turns"]
        for action in turn.get("actions") or []
        if action["capability"] == "plugin.params.inspect"
    ]
    assert len(inspects) == 1
    assert any(turn["observations"] for turn in episode["turns"])
