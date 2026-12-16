"""Original plugin, mix, and music episodes.

Prompts are commands. Targets are the actions those commands require.
Nothing here is a prose explanation of engineering.
"""

from __future__ import annotations

import random

from aeai.binding import pitch_name
from aeai.dsp import build_device, change_for, surface_params

_PRESETS = [
    ("subtractive_synth", "a short pluck", [("amp_attack", 8), ("amp_decay", 180), ("amp_sustain", 0), ("amp_release", 90), ("cutoff", 2200), ("resonance", 28)]),
    ("subtractive_synth", "a warm bass", [("osc2_semi", -12), ("cutoff", 180), ("resonance", 22), ("amp_attack", 5), ("amp_sustain", 80)]),
    ("subtractive_synth", "a bright lead", [("cutoff", 6400), ("resonance", 18), ("osc1_wave", "Saw"), ("amp_sustain", 70)]),
    ("subtractive_synth", "a slow pad", [("amp_attack", 900), ("amp_release", 2400), ("cutoff", 1400), ("unison_detune", 18), ("filter_env_amt", 25)]),
    ("parametric_eq", "a mud cut", [("low_mid_freq", 300), ("low_mid_gain", -3), ("low_mid_q", 1.4)]),
    ("parametric_eq", "a vocal high-pass", [("hpf_active", "On"), ("hpf_freq", 80)]),
    ("parametric_eq", "a little air", [("high_shelf_freq", 10000), ("high_shelf_gain", 2)]),
    ("parametric_eq", "a presence boost", [("high_mid_freq", 3500), ("high_mid_gain", 2), ("high_mid_q", 1.2)]),
    ("compressor", "peak control", [("threshold", -18), ("ratio", 4), ("attack", 15), ("release", 120), ("makeup", 2)]),
    ("compressor", "a slow punch", [("attack", 30), ("release", 180), ("ratio", 3), ("threshold", -16)]),
    ("reverb", "a tight room", [("decay_time", 0.8), ("predelay", 15), ("mix", 12)]),
    ("reverb", "a dark tail", [("decay_time", 2.4), ("damping", 4000), ("mix", 18), ("low_cut", 120)]),
    ("delay", "a dotted-eighth echo", [("sync_mode", "Tempo_Sync"), ("sync_div", "1/8D"), ("feedback", 28), ("mix", 18)]),
    ("delay", "a short slap", [("sync_mode", "Free_ms"), ("delay_time", 90), ("feedback", 8), ("mix", 14)]),
    ("saturator", "light tape", [("curve_type", "Tape"), ("drive", 6), ("mix", 40), ("output_gain", -2)]),
    ("limiter", "a quiet ceiling", [("ceiling", -1), ("threshold", -3), ("release", 50)]),
]

_NEGATIVES = [
    "Enable the sidechain key from the kick.",
    "Load a convolution impulse of a stairwell.",
    "Turn on the wavetable oscillator and scan it with an LFO.",
    "Switch this EQ to mid-side and cut the sides.",
    "Freeze the track in place.",
    "Open the spectral editor and remove the hiss.",
    "Enable MPE so each finger bends on its own.",
]


def _episode(episode_id, source, request, turns, **flags):
    base = {
        "id": episode_id,
        "source": source,
        "request": request,
        "context": {},
        "turns": turns,
        "meter": [4, 4],
        "tempo": None,
        "note_kind": "none",
        "allow_phys": True,
        "preserve_time": False,
        "split_override": None,
    }
    base.update(flags)
    return base


def _set_turn(track, device, changes, params, discovery, rng):
    set_action = {
        "capability": "plugin.params.set",
        "args": {"track": track, "device": device, "changes": changes},
    }
    surface = surface_params(params)
    if discovery == "prefetch":
        return [{"actions": [set_action], "observations": [], "text": ""}], surface
    if discovery == "inspect":
        return [
            {
                "actions": [{"capability": "plugin.params.inspect", "args": {"track": track, "device": device}}],
                "observations": [{"type": "params", "params": surface}],
                "text": "",
            },
            {"actions": [set_action], "observations": [], "text": ""},
        ], None
    finds = []
    observations = []
    if rng.random() < 0.25:
        finds.append({"capability": "plugin.params.find", "args": {"track": track, "device": device, "query": "zzzz"}})
        observations.append({"type": "params", "params": {}})
    seen = set()
    for change in changes:
        query = change["name"].lower()[:4]
        if query in seen:
            continue
        seen.add(query)
        matched = {name: fields for name, fields in surface.items() if query in name.lower()}
        finds.append({"capability": "plugin.params.find", "args": {"track": track, "device": device, "query": query}})
        observations.append({"type": "params", "params": matched})
    return [
        {"actions": finds, "observations": observations, "text": ""},
        {"actions": [set_action], "observations": [], "text": ""},
    ], None


def plugin_episodes(rng: random.Random, count: int) -> list[dict]:
    episodes = []
    archetypes = [row[0] for row in _PRESETS]
    index = 0
    while len(episodes) < count:
        archetype, label, targets = _PRESETS[index % len(_PRESETS)]
        index += 1
        params = build_device(rng, archetype, omit_prob=0.05)
        changes = []
        for concept, phys in targets:
            change = change_for(params, concept, phys)
            if change:
                changes.append(change)
        if len(changes) < 1:
            continue
        track = rng.randint(1, 16)
        device = rng.randint(0, 4)
        discovery = rng.choice(["prefetch", "find", "inspect"])
        if index % 2 == 0:
            request = f"Make this {label}."
        else:
            bits = [f"{change['name']} to {change['phys']} {change['unit']}" for change in changes[:3]]
            request = "Set " + ", ".join(bits) + "."
        turns, prefetch = _set_turn(track, device, changes, params, discovery, rng)
        episode = _episode(f"plugin-{len(episodes):04d}", "synth_plugin", request, turns, allow_phys=True)
        episode["context"] = {"track": track, "device": device}
        if prefetch:
            episode["context"]["prefetch"] = prefetch
        episodes.append(episode)
        if len(episodes) >= count:
            break
        # A request for a control this archetype does not have.
        if len(episodes) < count and rng.random() < 0.35:
            track = rng.randint(1, 16)
            device = rng.randint(0, 4)
            device_params = build_device(rng, rng.choice(archetypes), omit_prob=0.0)
            turns = [
                {
                    "actions": [{"capability": "plugin.params.inspect", "args": {"track": track, "device": device}}],
                    "observations": [{"type": "params", "params": surface_params(device_params)}],
                    "text": "",
                },
                {
                    "actions": [],
                    "observations": [],
                    "text": "That control is not on this device.",
                    "code": "missing_control",
                },
            ]
            episode = _episode(
                f"plugin-{len(episodes):04d}",
                "synth_plugin",
                rng.choice(_NEGATIVES),
                turns,
                allow_phys=False,
            )
            episode["context"] = {"track": track, "device": device}
            episodes.append(episode)
    return episodes[:count]


def _pitch(name: str, octave: int) -> int:
    table = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    pc = table[name[0]]
    if len(name) > 1 and name[1] == "#":
        pc += 1
    if len(name) > 1 and name[1] == "b":
        pc -= 1
    return (octave + 1) * 12 + pc


def _chord(root: str, octave: int, quality: str) -> list[int]:
    base = _pitch(root, octave)
    intervals = {"maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "min7": (0, 3, 7, 10)}[quality]
    return [base + step for step in intervals]


def _note(pitch, start, duration, velocity, role=None):
    item = {
        "pitch": int(pitch),
        "start": round(float(start), 4),
        "duration": round(float(duration), 4),
        "velocity": int(velocity),
    }
    if role:
        item["role"] = role
    return item


def _house(bars: int) -> list[dict]:
    notes = []
    for bar in range(bars):
        origin = bar * 4
        for beat in range(4):
            notes.append(_note(36, origin + beat, 0.5, 112, "kick"))
            notes.append(_note(42, origin + beat, 0.25, 70, "closed_hat"))
            notes.append(_note(42, origin + beat + 0.5, 0.25, 100, "closed_hat"))
        notes.append(_note(39, origin + 1, 0.5, 104, "clap"))
        notes.append(_note(39, origin + 3, 0.5, 104, "clap"))
    return notes


def _techno(bars: int) -> list[dict]:
    notes = []
    for bar in range(bars):
        origin = bar * 4
        for beat in range(4):
            notes.append(_note(36, origin + beat, 0.25, 118, "kick"))
        for step in range(16):
            notes.append(_note(42, origin + step * 0.25, 0.2, 64 if step % 4 else 90, "closed_hat"))
        notes.append(_note(39, origin + 1, 0.25, 96, "clap"))
        notes.append(_note(39, origin + 3, 0.25, 96, "clap"))
        notes.append(_note(46, origin + 3.5, 0.25, 88, "open_hat"))
    return notes


def _boom_bap(bars: int) -> list[dict]:
    notes = []
    for bar in range(bars):
        origin = bar * 4
        notes.append(_note(36, origin, 0.4, 114, "kick"))
        notes.append(_note(36, origin + 2.5, 0.3, 96, "kick"))
        notes.append(_note(38, origin + 1, 0.3, 110, "snare"))
        notes.append(_note(38, origin + 3, 0.3, 108, "snare"))
        for step in range(8):
            # Light swing: offbeats land a little late.
            start = origin + step * 0.5 + (0.04 if step % 2 else 0.0)
            notes.append(_note(42, start, 0.2, 78 if step % 2 else 60, "closed_hat"))
    return notes


def _trap(bars: int) -> list[dict]:
    notes = []
    for bar in range(bars):
        origin = bar * 4
        notes.append(_note(36, origin, 0.4, 116, "kick"))
        notes.append(_note(36, origin + 2.25, 0.25, 100, "kick"))
        notes.append(_note(38, origin + 1, 0.3, 112, "snare"))
        notes.append(_note(38, origin + 3, 0.3, 112, "snare"))
        for step in range(8):
            notes.append(_note(42, origin + step * 0.5, 0.15, 70, "closed_hat"))
        if bar == bars - 1:
            for step in range(8):
                notes.append(_note(42, origin + 3 + step * 0.125, 0.1, 60 + step * 6, "closed_hat"))
    return notes


def _bass(root_midi: int, bars: int, pattern: str) -> list[dict]:
    notes = []
    for bar in range(bars):
        origin = bar * 4
        if pattern == "syncopated":
            hits = [(0, 0.75, 104), (1.5, 0.5, 92), (2.5, 0.75, 100), (3.5, 0.4, 84)]
        else:
            hits = [(0, 1.5, 108), (2, 1.5, 100)]
        for start, duration, velocity in hits:
            notes.append(_note(root_midi, origin + start, duration, velocity))
    return notes


def _progression(chords: list[tuple[str, str]], octave: int) -> list[dict]:
    notes = []
    for index, (root, quality) in enumerate(chords):
        for pitch in _chord(root, octave, quality):
            notes.append(_note(pitch, index * 4, 3.5, 88))
    return notes


_PROGRESSIONS = [
    ("Am F C G", [("A", "min"), ("F", "maj"), ("C", "maj"), ("G", "maj")], "A minor"),
    ("Dm G C Am", [("D", "min"), ("G", "maj"), ("C", "maj"), ("A", "min")], "C major"),
    ("F#m D A E", [("F#", "min"), ("D", "maj"), ("A", "maj"), ("E", "maj")], "F# minor"),
    ("Em C G D", [("E", "min"), ("C", "maj"), ("G", "maj"), ("D", "maj")], "E minor"),
]


def music_episodes(rng: random.Random, count: int) -> list[dict]:
    episodes = []
    builders = ["house", "techno", "boom_bap", "trap", "chords", "bass", "edit", "stack"]
    while len(episodes) < count:
        kind = builders[len(episodes) % len(builders)]
        track = rng.randint(1, 8)
        slot = rng.randint(0, 3)
        bars = 2
        if kind in ("house", "techno", "boom_bap", "trap"):
            tempo = {"house": 124, "techno": 132, "boom_bap": 92, "trap": 140}[kind]
            notes = {"house": _house, "techno": _techno, "boom_bap": _boom_bap, "trap": _trap}[kind](bars)
            request = {
                "house": f"Write {bars} bars of house drums. Kick on every beat, clap on 2 and 4, closed hat on 8ths with the offbeat louder.",
                "techno": f"Write {bars} bars of techno drums. Kick on every beat, closed hat on 16ths, clap on 2 and 4, open hat on the last 16th of each bar.",
                "boom_bap": f"Write {bars} bars of boom-bap drums. Kick on 1 and the and of 3, snare on 2 and 4, swung closed hats.",
                "trap": f"Write {bars} bars of trap drums. Sparse kick, snare on 2 and 4, closed hats on 8ths, and a hat roll into the last bar.",
            }[kind]
            action = {
                "capability": "clip.notes.write",
                "args": {"track": track, "slot": slot, "mode": "replace", "notes": notes},
            }
            episode = _episode(
                f"music-{len(episodes):04d}",
                "synth_music",
                request,
                [{"actions": [action], "observations": [], "text": ""}],
                note_kind="drum",
                tempo=tempo,
                allow_phys=False,
                preserve_time=kind == "boom_bap",
            )
        elif kind == "chords":
            name, chords, key = _PROGRESSIONS[len(episodes) % len(_PROGRESSIONS)]
            notes = _progression(chords, 4)
            request = f"Write a 4-bar {name} progression in {key}. One chord per bar, root position, held for the bar, velocity 88."
            action = {
                "capability": "clip.notes.write",
                "args": {"track": track, "slot": slot, "mode": "replace", "notes": notes},
            }
            episode = _episode(
                f"music-{len(episodes):04d}",
                "synth_music",
                request,
                [{"actions": [action], "observations": [], "text": ""}],
                note_kind="tonal",
                tempo=rng.choice([96, 110, 120]),
                allow_phys=False,
            )
        elif kind == "bass":
            root_pitch = [33, 28, 38, 30][len(episodes) % 4]
            root_name = pitch_name(root_pitch)
            pattern = "syncopated" if len(episodes) % 2 == 0 else "held"
            notes = _bass(root_pitch, 4, pattern)
            if pattern == "syncopated":
                request = f"Write a 4-bar syncopated bassline on {root_name}. Hits on 1, the and of 2, the and of 3, and the and of 4."
            else:
                request = f"Write a 4-bar bassline on {root_name}, held for two beats starting on beats 1 and 3."
            action = {
                "capability": "clip.notes.write",
                "args": {"track": track, "slot": slot, "mode": "replace", "notes": notes},
            }
            episode = _episode(
                f"music-{len(episodes):04d}",
                "synth_music",
                request,
                [{"actions": [action], "observations": [], "text": ""}],
                note_kind="tonal",
                tempo=rng.choice([100, 122, 128]),
                allow_phys=False,
            )
        elif kind == "edit":
            op, amount, request = rng.choice(
                [
                    ("quantize", "1/16", "Quantize the clip to 1/16."),
                    ("quantize", "1/8", "Quantize the clip to 1/8."),
                    ("transpose", 3, "Transpose the clip up 3 semitones."),
                    ("transpose", -5, "Transpose the clip down 5 semitones."),
                    ("transpose", 12, "Transpose the clip up one octave."),
                    ("humanize", 0.35, "Humanize the clip a little. Depth 0.35."),
                    ("velocity", 1.15, "Raise note velocities by a factor of 1.15."),
                    ("velocity", 0.8, "Scale note velocities by 0.8."),
                ]
            )
            action = {
                "capability": "clip.notes.edit",
                "args": {"track": track, "slot": slot, "op": op, "amount": amount},
            }
            episode = _episode(
                f"music-{len(episodes):04d}",
                "synth_music",
                request,
                [{"actions": [action], "observations": [], "text": ""}],
                note_kind="none",
                allow_phys=False,
            )
        else:
            drums = _house(2)
            bass = _bass(33, 2, "held")
            chords = _progression([("A", "min"), ("F", "maj")], 4)
            # Two bars of the progression helper uses one chord per 4 beats, so pass 2 chords and then trim.
            chords = [note for note in chords if note["start"] < 8]
            request = (
                "Lay down 2 bars at 124 BPM. Drums on clip 0: house kick, clap, and offbeat hats. "
                "Bass on clip 1: A1 held on beats 1 and 3. Chords on clip 2: Am then F, one bar each, root position."
            )
            actions = [
                {"capability": "clip.notes.write", "args": {"track": track, "slot": 0, "mode": "replace", "notes": drums}},
                {"capability": "clip.notes.write", "args": {"track": track, "slot": 1, "mode": "replace", "notes": bass}},
                {"capability": "clip.notes.write", "args": {"track": track, "slot": 2, "mode": "replace", "notes": chords}},
            ]
            # Mixed drum and tonal pitches share one encoding. Keep MIDI numbers stable.
            for note in drums:
                note.pop("role", None)
            episode = _episode(
                f"music-{len(episodes):04d}",
                "synth_music",
                request,
                [{"actions": actions, "observations": [], "text": ""}],
                note_kind="tonal",
                tempo=124,
                allow_phys=False,
            )
            episode["context"] = {"track": track}
            episodes.append(episode)
            continue
        episode["context"] = {"track": track, "slot": slot}
        episodes.append(episode)
    return episodes[:count]


_TRACK_NAMES = ["kick", "snare", "hats", "bass", "chords", "lead", "vocal", "fx"]


def mix_episodes(rng: random.Random, count: int) -> list[dict]:
    episodes = []
    while len(episodes) < count:
        kind = len(episodes) % 8
        track = rng.randint(1, 8)
        if kind == 0:
            name = rng.choice(["vocal", "bass", "lead"])
            tracks = [{"track": i + 1, "name": _TRACK_NAMES[i]} for i in range(8)]
            # Place the named track at `track` and keep names unique.
            for item in tracks:
                if item["name"] == name:
                    item["name"] = "pad"
            tracks[track - 1]["name"] = name
            db = rng.choice([-2, -3, -4.5, 1.5])
            request = f"Set the {name} fader to {db} dB."
            turns = [
                {
                    "actions": [{"capability": "session.list_tracks", "args": {}}],
                    "observations": [{"type": "tracks", "tracks": tracks}],
                    "text": "",
                },
                {
                    "actions": [{"capability": "track.gain", "args": {"track": track, "db": db}}],
                    "observations": [],
                    "text": "",
                },
            ]
            episode = _episode(f"mix-{len(episodes):04d}", "synth_mix", request, turns, allow_phys=False)
        elif kind == 1:
            pan = rng.choice([-0.35, -0.15, 0.2, 0.4])
            side = "left" if pan < 0 else "right"
            request = f"Pan track {track} {abs(pan):.2f} to the {side}."
            action = {"capability": "track.pan", "args": {"track": track, "pan": pan}}
            episode = _episode(
                f"mix-{len(episodes):04d}",
                "synth_mix",
                request,
                [{"actions": [action], "observations": [], "text": ""}],
                allow_phys=False,
            )
            episode["context"] = {"track": track}
        elif kind == 2:
            request = f"Mute track {track}."
            action = {"capability": "track.mute", "args": {"track": track, "mute": True}}
            episode = _episode(
                f"mix-{len(episodes):04d}",
                "synth_mix",
                request,
                [{"actions": [action], "observations": [], "text": ""}],
                allow_phys=False,
            )
            episode["context"] = {"track": track}
        elif kind == 3:
            request = f"Solo track {track}."
            action = {"capability": "track.solo", "args": {"track": track, "solo": True}}
            episode = _episode(
                f"mix-{len(episodes):04d}",
                "synth_mix",
                request,
                [{"actions": [action], "observations": [], "text": ""}],
                allow_phys=False,
            )
            episode["context"] = {"track": track}
        elif kind == 4:
            amount = rng.choice([0.15, 0.25, 0.4])
            bus = rng.randint(1, 3)
            request = f"Send track {track} to bus {bus} at {amount}."
            action = {"capability": "track.send", "args": {"track": track, "bus": bus, "amount": amount}}
            episode = _episode(
                f"mix-{len(episodes):04d}",
                "synth_mix",
                request,
                [{"actions": [action], "observations": [], "text": ""}],
                allow_phys=False,
            )
            episode["context"] = {"track": track}
        elif kind == 5:
            role = rng.choice(["eq", "compressor", "reverb", "delay", "saturator", "limiter"])
            position = rng.randint(0, 3)
            request = f"Insert a {role} on track {track} at position {position}."
            action = {
                "capability": "plugin.insert",
                "args": {"track": track, "role": role, "position": position},
            }
            episode = _episode(
                f"mix-{len(episodes):04d}",
                "synth_mix",
                request,
                [{"actions": [action], "observations": [], "text": ""}],
                allow_phys=False,
            )
            episode["context"] = {"track": track}
        elif kind == 6:
            bpm = rng.choice([96, 110, 120, 124, 128, 140, 174])
            num, den = rng.choice([(4, 4), (3, 4), (6, 8)])
            request = f"Set the session to {bpm} BPM in {num}/{den}."
            actions = [
                {"capability": "transport.set_tempo", "args": {"bpm": bpm}},
                {"capability": "transport.set_meter", "args": {"numerator": num, "denominator": den}},
            ]
            episode = _episode(
                f"mix-{len(episodes):04d}",
                "synth_mix",
                request,
                [{"actions": actions, "observations": [], "text": ""}],
                meter=[num, den],
                tempo=bpm,
                allow_phys=False,
            )
        else:
            params = build_device(rng, "subtractive_synth", omit_prob=0.0)
            change_start = change_for(params, "cutoff", 220)
            change_end = change_for(params, "cutoff", 6000)
            if not change_start or not change_end:
                continue
            device = rng.randint(0, 2)
            request = "Automate the filter cutoff from 220 Hz to 6000 Hz across 8 bars."
            action = {
                "capability": "plugin.automation.write",
                "args": {
                    "track": track,
                    "device": device,
                    "name": change_start["name"],
                    "points": [
                        {"beat": 0, "norm": change_start["norm"], "phys": change_start["phys"]},
                        {"beat": 32, "norm": change_end["norm"], "phys": change_end["phys"]},
                    ],
                },
            }
            episode = _episode(
                f"mix-{len(episodes):04d}",
                "synth_mix",
                request,
                [{"actions": [action], "observations": [], "text": ""}],
                tempo=120,
                allow_phys=True,
            )
            episode["context"] = {
                "track": track,
                "device": device,
                "prefetch": surface_params(params),
            }
        episodes.append(episode)
    return episodes[:count]
