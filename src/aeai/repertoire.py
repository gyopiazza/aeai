"""Public-domain Bach chorales as tonal note episodes.

Pitch sequences are the Boulanger-Lewandowski encoding redistributed by
czhuang/JSB-Chorales-dataset (jsb-chorales-16th.pkl). Each timestep is the
MIDI pitches sounding on a 16th-note grid, so a frame at index i starts at
i * 0.25 beats. The pickle has no velocity; every note uses velocity 80.
A pitch held across consecutive frames is tied, so a quarter-note chord is
duration 1 rather than four repeated 16ths. Phrases are written from beat 0.

The pickle is cached under data/cache and is not vendored. Tests parse
tests/fixtures/chorale.json instead of using the network.

Merge episodes keep the source phrase on source_notes for the checker.
That list is not copied into the prompt. The prompt states the constraint;
the note list is the label.
"""

from __future__ import annotations

import json
import pickle
import re
import struct
from pathlib import Path
from urllib.request import urlopen

_JSB_URL = "https://github.com/czhuang/JSB-Chorales-dataset/raw/master/jsb-chorales-16th.pkl"
_JSB_NAME = "jsb-chorales-16th.pkl"
VELOCITY = 80

_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_MAJOR = (0, 2, 4, 5, 7, 9, 11)
_MINOR = (0, 2, 3, 5, 7, 8, 10)
_QUALITIES = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "maj7": (0, 4, 7, 11),
    "7": (0, 4, 7, 10),
    "min7": (0, 3, 7, 10),
    "m7b5": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9),
}
_SUFFIX = {
    "maj": "",
    "min": "m",
    "dim": "dim",
    "aug": "aug",
    "maj7": "maj7",
    "7": "7",
    "min7": "m7",
    "m7b5": "m7b5",
    "dim7": "dim7",
}
_BY_SUFFIX = {suffix: quality for quality, suffix in _SUFFIX.items()}
_EDITS = (
    ("transpose", 3, "Transpose the clip up 3 semitones."),
    ("transpose", -5, "Transpose the clip down 5 semitones."),
    ("transpose", 12, "Transpose the clip up one octave."),
    ("quantize", "1/16", "Quantize the clip to 1/16."),
    ("humanize", 0.35, "Humanize the clip. Depth 0.35."),
    ("velocity", 1.1, "Scale note velocities by 1.1."),
)
_KEY_RE = re.compile(r"in ([A-G]#?) (major|minor)")
_BEATS_RE = re.compile(r"(\d+) beats")
_SYMBOL_RE = re.compile(r"^([A-G]#?)(m7b5|dim7|maj7|m7|aug|dim|m|7)?$")


class _Dtype:
    def __init__(self, *args: object) -> None:
        self.args = args

    def __setstate__(self, state: object) -> None:
        self.state = state


def _scalar(dtype: object, raw: object) -> int:
    # Pitches are stored as numpy scalars. Read the bytes without numpy.
    if isinstance(raw, str):
        data = raw.encode("latin1")
    elif isinstance(raw, (bytes, bytearray)):
        data = bytes(raw)
    else:
        raise TypeError("numpy scalar")
    args = getattr(dtype, "args", ())
    code = args[0] if isinstance(args, tuple) and args and isinstance(args[0], str) else ""
    if code.startswith("f"):
        value = struct.unpack("<d", data[:8])[0]
        if value != int(value):
            raise ValueError("pitch")
        return int(value)
    if code.startswith(("i", "u")):
        return int.from_bytes(data[:8], "little", signed=code.startswith("i"))
    raise TypeError(code)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if "numpy" in module and name == "scalar":
            return _scalar
        if "numpy" in module:
            return _Dtype
        return super().find_class(module, name)


def _sequences(data: object) -> list[list[list[int]]]:
    if not isinstance(data, dict):
        raise TypeError("chorale file")
    sequences: list[list[list[int]]] = []
    for split in ("train", "valid", "test"):
        rows = data.get(split, [])
        if not isinstance(rows, list):
            raise TypeError("chorale split")
        for sequence in rows:
            sequences.append([[int(pitch) for pitch in step] for step in sequence])
    return sequences


def sequences_from_json(path: Path) -> list[list[list[int]]]:
    return _sequences(json.loads(path.read_text(encoding="utf-8")))


def _load_pickle(path: Path) -> list[list[list[int]]]:
    with path.open("rb") as handle:
        return _sequences(_Unpickler(handle, encoding="latin1").load())


def _download(cache: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache / f"{_JSB_NAME}.partial"
    try:
        with urlopen(_JSB_URL, timeout=60) as response:
            partial.write_bytes(response.read())
        partial.replace(cache / _JSB_NAME)
    finally:
        partial.unlink(missing_ok=True)


def _scale(root: int, mode: str) -> set[int]:
    steps = _MAJOR if mode == "major" else _MINOR
    return {(root + step) % 12 for step in steps}


def _named(pcs: set[int]) -> list[tuple[int, str]]:
    return [
        (root, quality)
        for root in range(12)
        for quality, steps in _QUALITIES.items()
        if pcs == {(root + step) % 12 for step in steps}
    ]


def _tones(root: int, quality: str) -> set[int]:
    return {(root + step) % 12 for step in _QUALITIES[quality]}


def _key(chords: list[tuple[int, ...]]) -> str | None:
    named = _named({pitch % 12 for pitch in chords[-1]})
    if len(named) != 1:
        return None
    root = named[0][0]
    pcs = {pitch % 12 for chord in chords for pitch in chord}
    fits = [mode for mode in ("major", "minor") if pcs <= _scale(root, mode)]
    if len(fits) != 1:
        return None
    return f"{_NAMES[root]} {fits[0]}"


def _symbols(chords: list[tuple[int, ...]]) -> list[str] | None:
    symbols = []
    for chord in chords:
        named = _named({pitch % 12 for pitch in chord[1:]})
        if len(named) != 1:
            return None
        root, quality = named[0]
        if chord[0] % 12 not in _tones(root, quality):
            return None
        symbols.append(f"{_NAMES[root]}{_SUFFIX[quality]}")
    return symbols


def _frame(step: list[int]) -> tuple[int, ...]:
    return tuple(sorted({int(pitch) for pitch in step if 21 <= int(pitch) <= 108}))


def _windows(run: list[tuple[int, ...]]) -> list[list[tuple[int, ...]]]:
    phrases = []
    start = 0
    while start + 8 <= len(run):
        chosen = run[start : start + 8]
        for length in (16, 12, 8):
            if start + length <= len(run) and _key(run[start : start + length]):
                chosen = run[start : start + length]
                break
        phrases.append(chosen)
        start += len(chosen)
    return phrases


def _phrases(sequence: list[list[int]]) -> list[list[tuple[int, ...]]]:
    frames = [_frame(step) for step in sequence]
    chords: list[tuple[int, ...] | None] = []
    for index in range(0, len(frames) - len(frames) % 4, 4):
        group = frames[index : index + 4]
        head = group[0]
        chords.append(head if head and len(head) >= 3 and all(frame == head for frame in group) else None)
    phrases: list[list[tuple[int, ...]]] = []
    run: list[tuple[int, ...]] = []
    for chord in chords + [None]:
        if chord is None:
            phrases.extend(_windows(run))
            run = []
        else:
            run.append(chord)
    return phrases


def _note(pitch: int, start: float) -> dict:
    return {"pitch": pitch, "start": start, "duration": 1.0, "velocity": VELOCITY}


def _voices(chords: list[tuple[int, ...]]) -> list[dict]:
    return [_note(pitch, float(index)) for index, chord in enumerate(chords) for pitch in chord]


def _bass_notes(chords: list[tuple[int, ...]]) -> list[dict]:
    return [_note(chord[0], float(index)) for index, chord in enumerate(chords)]


def _soprano_doubles(notes: list[dict]) -> list[dict] | None:
    by_start: dict[float, list[int]] = {}
    for note in notes:
        by_start.setdefault(float(note["start"]), []).append(int(note["pitch"]))
    added = []
    for start, pitches in sorted(by_start.items()):
        pitch = max(pitches) + 12
        if pitch > 127 or pitch in pitches:
            return None
        added.append(_note(pitch, start))
    return added


def _quote(notes: list[dict]) -> str:
    return "\n".join(
        f"{note['pitch']} {note['start']:g} {note['duration']:g} {note['velocity']}" for note in notes
    )


def _write(track: int, slot: int, mode: str, notes: list[dict]) -> dict:
    return {
        "capability": "clip.notes.write",
        "args": {"track": track, "slot": slot, "mode": mode, "notes": notes},
    }


def _episode(request: str, action: dict, track: int, slot: int) -> dict:
    return {
        "id": "",
        "source": "repertoire",
        "request": request,
        "context": {"track": track, "slot": slot},
        "turns": [{"actions": [action], "observations": [], "text": ""}],
        "meter": [4, 4],
        "tempo": None,
        "note_kind": "tonal",
        "allow_phys": False,
        "preserve_time": True,
        "split_override": None,
    }


def _tasks(chords: list[tuple[int, ...]], phrase_index: int) -> list[dict]:
    notes = _voices(chords)
    if not notes or len(notes) > 64:
        return []
    episodes = []
    beats = len(chords)
    key = _key(chords)
    if key:
        four = "four-part, " if all(len(chord) == 4 for chord in chords) else ""
        request = f"Voice this chorale phrase in {key}, {four}quarter-note homophony, {beats} beats."
        episodes.append(_episode(request, _write(1, 0, "replace", notes), 1, 0))
    symbols = _symbols(chords)
    if symbols:
        request = f"Write the bass under this chorale, {beats} beats. Chords: {', '.join(symbols)}."
        episodes.append(_episode(request, _write(2, 0, "replace", _bass_notes(chords)), 2, 0))
    op, amount, sentence = _EDITS[phrase_index % len(_EDITS)]
    request = f"Current clip (pitch start duration velocity):\n{_quote(notes)}\n{sentence}"
    edit = {"capability": "clip.notes.edit", "args": {"track": 1, "slot": 0, "op": op, "amount": amount}}
    episodes.append(_episode(request, edit, 1, 0))
    doubled = _soprano_doubles(notes)
    if doubled:
        episode = _episode("Double the soprano up an octave.", _write(1, 0, "merge", doubled), 1, 0)
        episode["source_notes"] = [dict(note) for note in notes]
        episodes.append(episode)
    return episodes


def _parse_notes(text: str) -> list[dict]:
    notes = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 4 or not parts[0].lstrip("-").isdigit() or not parts[3].lstrip("-").isdigit():
            continue
        try:
            notes.append(
                {
                    "pitch": int(parts[0]),
                    "start": float(parts[1]),
                    "duration": float(parts[2]),
                    "velocity": int(parts[3]),
                }
            )
        except ValueError:
            continue
    return notes


def _by_start(notes: list[dict]) -> dict[float, list[int]]:
    grouped: dict[float, list[int]] = {}
    for note in notes:
        grouped.setdefault(float(note["start"]), []).append(int(note["pitch"]))
    return grouped


def _check_values(notes: list[dict]) -> None:
    if not notes or len(notes) > 64:
        raise AssertionError("note count")
    for note in notes:
        pitch, velocity = note["pitch"], note["velocity"]
        if type(pitch) is not int or not 0 <= pitch <= 127:
            raise AssertionError("pitch")
        if type(velocity) is not int or not 1 <= velocity <= 127:
            raise AssertionError("velocity")
        if note["duration"] <= 0:
            raise AssertionError("duration")


def _check_shape(episode: dict, action: dict) -> None:
    if episode.get("source") != "repertoire" or episode.get("note_kind") != "tonal":
        raise AssertionError("episode")
    if episode.get("allow_phys") is not False or episode.get("preserve_time") is not True:
        raise AssertionError("flags")
    context = episode.get("context") or {}
    args = action["args"]
    if args.get("track") != context.get("track") or args.get("slot") != context.get("slot"):
        raise AssertionError("context")


def _parse_symbol(symbol: str) -> tuple[int, str]:
    match = _SYMBOL_RE.fullmatch(symbol)
    if not match:
        raise AssertionError("symbol")
    return _NAMES.index(match.group(1)), _BY_SUFFIX[match.group(2) or ""]


def _check_edit(request: str, args: dict) -> None:
    if "notes" in args or not _parse_notes(request):
        raise AssertionError("edit")
    op, amount = args.get("op"), args.get("amount")
    if op == "transpose" and type(amount) is int:
        if amount == 12 and "up one octave" in request:
            return
        direction = "up" if amount > 0 else "down"
        if amount and f"{direction} {abs(amount)} semitones" in request:
            return
    if op == "quantize" and isinstance(amount, str) and "/" in amount and amount in request:
        return
    if op == "humanize" and type(amount) is float and 0 <= amount <= 1 and f"Depth {amount:g}" in request:
        return
    if op == "velocity" and type(amount) is float and f"{amount:g}" in request:
        return
    raise AssertionError("edit")


def _check_harmony(request: str, notes: list[dict]) -> None:
    if _parse_notes(request):
        raise AssertionError("leaked")
    match = _KEY_RE.search(request)
    beats_match = _BEATS_RE.search(request)
    if not match or not beats_match:
        raise AssertionError("key")
    allowed = _scale(_NAMES.index(match.group(1)), match.group(2))
    for note in notes:
        if note["pitch"] % 12 not in allowed:
            raise AssertionError("out of scale")
    if "quarter-note homophony" in request:
        for note in notes:
            if note["duration"] != 1 or note["start"] != int(note["start"]):
                raise AssertionError("homophony")
    grouped = _by_start(notes)
    if not grouped or all(len(set(pitches)) <= 1 for pitches in grouped.values()):
        raise AssertionError("monophonic")
    if "four-part" in request and any(len(set(pitches)) != 4 for pitches in grouped.values()):
        raise AssertionError("four-part")
    beats = int(beats_match.group(1))
    if {int(note["start"]) for note in notes} != set(range(beats)):
        raise AssertionError("beats")


def _check_bass(request: str, notes: list[dict]) -> None:
    if _parse_notes(request) or "Chords:" not in request:
        raise AssertionError("bass")
    symbols = [part.strip(" .") for part in request.split("Chords:", 1)[1].split(",") if part.strip(" .")]
    ordered = sorted(notes, key=lambda note: (note["start"], note["pitch"]))
    if len(ordered) != len(symbols):
        raise AssertionError("bass")
    for index, (note, symbol) in enumerate(zip(ordered, symbols)):
        root, quality = _parse_symbol(symbol)
        if note["start"] != index or note["pitch"] % 12 not in _tones(root, quality):
            raise AssertionError("bass tone")


def _check_merge(episode: dict, request: str, notes: list[dict]) -> None:
    if _parse_notes(request) or "double the soprano" not in request.lower():
        raise AssertionError("merge")
    source = episode.get("source_notes")
    if not isinstance(source, list) or not source:
        raise AssertionError("merge source")
    _check_values(source)
    source_events = {(float(note["start"]), int(note["pitch"])) for note in source}
    if any((float(note["start"]), int(note["pitch"])) in source_events for note in notes):
        raise AssertionError("repeated source")
    expected = []
    for start, pitches in sorted(_by_start(source).items()):
        pitch = max(pitches) + 12
        if pitch > 127 or pitch in pitches:
            raise AssertionError("soprano")
        expected.append((start, pitch))
    got = sorted((float(note["start"]), int(note["pitch"])) for note in notes)
    if got != expected:
        raise AssertionError("octave")


def check_episode(episode: dict) -> None:
    actions = [action for turn in episode.get("turns") or [] for action in turn.get("actions") or []]
    if len(actions) != 1:
        raise AssertionError("actions")
    action = actions[0]
    _check_shape(episode, action)
    request = episode.get("request") or ""
    capability = action.get("capability")
    args = action["args"]
    if capability == "clip.notes.edit":
        _check_edit(request, args)
        return
    if capability != "clip.notes.write":
        raise AssertionError("capability")
    notes = args.get("notes")
    if not isinstance(notes, list):
        raise AssertionError("notes")
    _check_values(notes)
    mode = args.get("mode")
    if mode == "merge":
        _check_merge(episode, request, notes)
        return
    if mode != "replace":
        raise AssertionError("mode")
    if request.startswith("Write the bass"):
        _check_bass(request, notes)
        return
    if request.startswith("Voice this chorale"):
        _check_harmony(request, notes)
        return
    raise AssertionError("request")


def _tie(frames: list[tuple[int, ...]]) -> list[dict]:
    active: dict[int, float] = {}
    notes: list[dict] = []

    def close(pitch: int, end: float) -> None:
        start = active.pop(pitch)
        duration = round(end - start, 4)
        if duration > 0:
            notes.append(
                {"pitch": pitch, "start": start, "duration": duration, "velocity": VELOCITY}
            )

    for index, frame in enumerate(frames):
        now = index * 0.25
        sounding = set(frame)
        for pitch in [pitch for pitch in active if pitch not in sounding]:
            close(pitch, now)
        for pitch in sounding:
            if pitch not in active:
                active[pitch] = now
    end = len(frames) * 0.25
    for pitch in list(active):
        close(pitch, end)
    notes.sort(key=lambda note: (note["start"], note["pitch"]))
    return notes


def _window_key(frames: list[tuple[int, ...]]) -> str | None:
    chord = next((frame for frame in reversed(frames) if len(frame) >= 3), None)
    if chord is None:
        return None
    named = _named({pitch % 12 for pitch in chord})
    if len(named) != 1:
        return None
    root = named[0][0]
    pcs = {pitch % 12 for frame in frames for pitch in frame}
    fits = [mode for mode in ("major", "minor") if pcs <= _scale(root, mode)]
    if len(fits) != 1:
        return None
    return f"{_NAMES[root]} {fits[0]}"


def _grid_harmony(sequence: list[list[int]]) -> list[dict]:
    frames = [_frame(step) for step in sequence]
    episodes = []
    start = 0
    while start + 16 <= len(frames):
        chosen = None
        for sixteenths in (32, 16):
            if start + sixteenths > len(frames):
                continue
            window = frames[start : start + sixteenths]
            key = _window_key(window)
            if key is None:
                continue
            notes = _tie(window)
            beats = sixteenths // 4
            if not notes or len(notes) > 64:
                continue
            if {int(note["start"]) for note in notes} != set(range(beats)):
                continue
            request = f"Voice this chorale phrase in {key}, {beats} beats."
            episode = _episode(request, _write(1, 0, "replace", notes), 1, 0)
            try:
                check_episode(episode)
            except AssertionError:
                continue
            episodes.append(episode)
            chosen = sixteenths
            break
        start += chosen or 16
    return episodes


def _accept(episodes: list[dict], pending: list[dict], count: int) -> bool:
    for episode in pending:
        if len(episodes) >= count:
            return True
        episode["id"] = f"repertoire-{len(episodes):04d}"
        try:
            check_episode(episode)
        except AssertionError:
            continue
        episodes.append(episode)
    return len(episodes) >= count


def episodes_from_sequences(sequences: list[list[list[int]]], count: int) -> list[dict]:
    if count <= 0:
        return []
    harmony: list[dict] = []
    later: list[dict] = []
    phrase_index = 0
    for sequence in sequences:
        for chords in _phrases(sequence):
            for episode in _tasks(chords, phrase_index):
                request = episode["request"]
                if request.startswith(("Voice this chorale", "Write the bass")):
                    harmony.append(episode)
                else:
                    later.append(episode)
            phrase_index += 1
        harmony.extend(_grid_harmony(sequence))
    # Keep the chorale phrases, and leave about a quarter of the budget for
    # edits and octave doubles of those same phrases.
    harmony_budget = count if count <= 4 else count - max(1, count // 4)
    episodes: list[dict] = []
    _accept(episodes, harmony, harmony_budget)
    _accept(episodes, later, count)
    return episodes


def repertoire_episodes(cache: Path, count: int) -> tuple[list[dict], str]:
    target = cache / _JSB_NAME
    cached = target.exists()
    try:
        if not cached:
            _download(cache)
        sequences = _load_pickle(target)
    except Exception as exc:
        if not cached:
            target.unlink(missing_ok=True)
        return [], f"repertoire skipped: {exc}"
    episodes = episodes_from_sequences(sequences, count)
    how = "jsb cache hit" if cached else "jsb downloaded"
    return episodes, f"repertoire {len(episodes)} ({how})"
