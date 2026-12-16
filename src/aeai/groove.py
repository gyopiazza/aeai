"""Groove MIDI Dataset (CC BY 4.0) as abstract drum-write actions.

The download is the MIDI-only archive, about 3 MB.
https://magenta.tensorflow.org/datasets/groove
"""

from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

from aeai.midi_read import parse_smf

GROOVE_URL = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip"
GROOVE_SHA256 = "651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e"

PITCH_ROLE = {
    35: "kick",
    36: "kick",
    38: "snare",
    40: "snare",
    37: "rim",
    39: "clap",
    42: "closed_hat",
    44: "closed_hat",
    46: "open_hat",
    41: "tom_lo",
    43: "tom_lo",
    45: "tom_lo",
    47: "tom_mid",
    48: "tom_mid",
    50: "tom_hi",
    51: "ride",
    53: "ride",
    59: "ride",
    49: "crash",
    55: "crash",
    57: "crash",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_groove(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / "groove-v1.0.0-midionly.zip"
    if target.exists() and _sha256(target) == GROOVE_SHA256:
        return target
    with urlopen(GROOVE_URL, timeout=60) as response:
        target.write_bytes(response.read())
    found = _sha256(target)
    if found != GROOVE_SHA256:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"Groove MIDI checksum mismatch: {found}")
    return target


def _meter(text: str) -> tuple[int, int]:
    cleaned = (text or "4-4").replace("/", "-")
    parts = cleaned.split("-")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return 4, 4


def _clip(notes: list[dict], meter: tuple[int, int], bars: int) -> list[dict]:
    bar_len = meter[0] * 4 / meter[1]
    limit = bars * bar_len
    clipped = []
    for note in notes:
        if note["start"] >= limit:
            continue
        duration = min(note["duration"], round(limit - note["start"], 4))
        if duration <= 0:
            continue
        role = PITCH_ROLE.get(note["pitch"])
        if not role:
            continue
        clipped.append({**note, "duration": round(duration, 4), "role": role})
    return clipped


def groove_request(style: str, bpm: float, meter: tuple[int, int], roles: list[str]) -> str:
    seen: list[str] = []
    for role in roles:
        if role not in seen:
            seen.append(role)
    return (
        f"Write two bars of {style} drums at {bpm:g} BPM in {meter[0]}/{meter[1]}. "
        f"Roles: {', '.join(seen)}."
    )


def load_groove(cache: Path, limits: dict[str, int]) -> tuple[list[dict], str]:
    try:
        archive_path = download_groove(cache)
    except Exception as exc:  # network or checksum
        return [], f"groove skipped: {exc}"
    episodes = []
    counts = {"train": 0, "validation": 0, "test": 0}
    split_map = {"train": "train", "validation": "val", "test": "holdout"}
    with zipfile.ZipFile(archive_path) as archive:
        info_name = next(name for name in archive.namelist() if name.endswith("info.csv"))
        rows = list(csv.DictReader(io.TextIOWrapper(archive.open(info_name), encoding="utf-8")))
        rows.sort(key=lambda row: row.get("midi_filename", ""))
        for row in rows:
            gmd_split = (row.get("split") or "train").strip()
            if counts.get(gmd_split, 0) >= limits.get(gmd_split, 0):
                continue
            midi_name = row.get("midi_filename") or ""
            member = next((name for name in archive.namelist() if name.endswith(midi_name)), None)
            if member is None:
                continue
            try:
                _, notes = parse_smf(archive.read(member))
            except (ValueError, zipfile.BadZipFile):
                continue
            meter = _meter(row.get("time_signature") or "4-4")
            clipped = _clip(notes, meter, bars=2)
            if not clipped or len(clipped) > 64:
                continue
            style = (row.get("style") or "drum").replace("/", " ")
            try:
                bpm = round(float(row.get("bpm") or 120), 2)
            except ValueError:
                bpm = 120
            request = groove_request(style, bpm, meter, [note["role"] for note in clipped])
            episode_index = counts[gmd_split]
            counts[gmd_split] += 1
            episodes.append(
                {
                    "id": f"groove-{gmd_split}-{episode_index:04d}",
                    "source": "groove",
                    "request": request,
                    "context": {"track": 1, "slot": 0},
                    "turns": [
                        {
                            "actions": [
                                {
                                    "capability": "clip.notes.write",
                                    "args": {
                                        "track": 1,
                                        "slot": 0,
                                        "mode": "replace",
                                        "notes": clipped,
                                    },
                                }
                            ],
                            "observations": [],
                            "text": "",
                        }
                    ],
                    "meter": list(meter),
                    "tempo": bpm,
                    "note_kind": "drum",
                    "allow_phys": False,
                    "preserve_time": True,
                    "split_override": split_map.get(gmd_split, "train"),
                }
            )
    return episodes, f"groove episodes {len(episodes)}"
