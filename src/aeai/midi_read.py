"""A small Standard MIDI File reader. Returns note events in quarter-note beats."""

from __future__ import annotations


def _vlq(data: bytes, index: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[index]
        index += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, index


def _track_notes(chunk: bytes) -> list[tuple[int, int, int, int]]:
    """Return (start_tick, duration_ticks, pitch, velocity)."""
    index = 0
    tick = 0
    status = 0
    sounding: dict[tuple[int, int], tuple[int, int]] = {}
    notes = []
    while index < len(chunk):
        delta, index = _vlq(chunk, index)
        tick += delta
        if index >= len(chunk):
            break
        if chunk[index] & 0x80:
            status = chunk[index]
            index += 1
        if index >= len(chunk):
            break
        if status == 0xFF:
            index += 1
            if index > len(chunk):
                break
            length, index = _vlq(chunk, index)
            index += length
            continue
        if status in (0xF0, 0xF7):
            length, index = _vlq(chunk, index)
            index += length
            continue
        kind = status & 0xF0
        channel = status & 0x0F
        if kind in (0xC0, 0xD0):
            index += 1
            continue
        if kind not in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
            break
        if index + 1 >= len(chunk):
            break
        data1 = chunk[index]
        data2 = chunk[index + 1]
        index += 2
        if kind == 0x90 and data2 > 0:
            sounding[(channel, data1)] = (tick, data2)
        elif kind in (0x80, 0x90):
            key = (channel, data1)
            if key in sounding:
                start, velocity = sounding.pop(key)
                notes.append((start, max(tick - start, 1), data1, velocity))
    end_tick = tick
    for (channel, pitch), (start, velocity) in sounding.items():
        notes.append((start, max(end_tick - start, 1), pitch, velocity))
        _ = channel
    notes.sort()
    return notes


def parse_smf(data: bytes) -> tuple[int, list[dict]]:
    if data[:4] != b"MThd":
        raise ValueError("not a standard MIDI file")
    header_len = int.from_bytes(data[4:8], "big")
    track_count = int.from_bytes(data[10:12], "big")
    division = int.from_bytes(data[12:14], "big")
    if division & 0x8000:
        raise ValueError("SMPTE timing is not supported")
    ppq = division or 480
    pos = 8 + header_len
    events = []
    for _ in range(track_count):
        if data[pos : pos + 4] != b"MTrk":
            break
        length = int.from_bytes(data[pos + 4 : pos + 8], "big")
        pos += 8
        events.extend(_track_notes(data[pos : pos + length]))
        pos += length
    notes = []
    for start, duration, pitch, velocity in events:
        notes.append(
            {
                "pitch": pitch,
                "start": round(start / ppq, 4),
                "duration": round(duration / ppq, 4),
                "velocity": velocity,
            }
        )
    return ppq, notes
