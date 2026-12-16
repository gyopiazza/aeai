"""Serum 1 and Serum 2 patches as plugin parameter changes.

data/raw/serum/patches.jsonl is a parameter extract of the Azpex banks in the
user's preset folder (Serum Bank Vol 1, Ultraviolet, Serum Bank V2, Serum
Bank IV, and the Serum 2 saves). Those presets are commercial. This extract
is not covered by the MIT license at the repository root. Wavetable audio is
not included.

Serum 1 .fxp files are a VST2 FPCh chunk (plugin id XfsX) around one zlib
stream. Parameters 0..227 are float32 values at offset 0x3460, each stored
normalised to 0..1. Display curves are the ones measured from Serum's own
read-out: cutoff is 8 * (22050/8)^n Hz, envelope times are 32 * n^5 seconds,
and menu parameters are index / (count - 1).

Serum 2 .SerumPreset files are an XferJson header, then a zstd frame of CBOR.
plainParams stores real units and omits anything left at the default, so the
extract fills those defaults before applying the same display curves.
"""

from __future__ import annotations

import json
import re
import struct
import zlib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "serum" / "patches.jsonl"

_FILTER = (
    "MG Low 6", "MG Low 12", "MG Low 18", "MG Low 24",
    "Low 6", "Low 12", "Low 18", "Low 24",
    "High 6", "High 12", "High 18", "High 24",
    "Band 12", "Band 24", "Peak 12", "Peak 24",
    "Notch 12", "Notch 24",
    "LH 6", "LH 12", "LB 12", "LP 12", "LN 12",
    "HB 12", "HP 12", "HN 12", "BP 12", "BN 12", "PP 12", "PN 12", "NN 12",
    "L/B/H 12", "L/B/H 24", "L/P/H 12", "L/P/H 24", "L/N/H 12", "L/N/H 24",
    "B/P/N 12", "B/P/N 24",
    "Cmb +", "Cmb -", "Cmb L6+", "Cmb L6-", "Cmb H6+", "Cmb H6-", "Cmb HL6+", "Cmb HL6-",
    "Flg +", "Flg -", "Flg L6+", "Flg L6-", "Flg H6+", "Flg H6-", "Flg HL6+", "Flg HL6-",
    "Phs 12+", "Phs 12-", "Phs 24+", "Phs 24-", "Phs 36+", "Phs 36-",
    "Phs 48+", "Phs 48-", "Phs 48L6+", "Phs 48L6-", "Phs 48H6+", "Phs 48H6-",
    "Phs 48HL6+", "Phs 48HL6-", "FPhs 12HL6+", "FPhs 12HL6-",
    "Low EQ 6", "Low EQ 12", "Band EQ 12", "High EQ 6", "High EQ 12",
    "Ring Mod", "Ring Modx2", "SampHold", "SampHold-", "Combs", "Allpasses", "Reverb",
    "French LP", "German LP", "Add Bass", "Formant-I", "Formant-II", "Formant-III",
    "Bandreject", "Dist.Comb 1 LP", "Dist.Comb 1 BP", "Dist.Comb 2 LP", "Dist.Comb 2 BP",
    "Scream LP", "Scream BP",
)
_WARP = (
    "Off", "Sync", "Sync 1/2 Win.", "Sync Window",
    "Bend +", "Bend -", "Bend +/-", "PWM",
    "Asym +", "Asym -", "Asym +/-", "Flip", "Mirror",
    "Remap 1", "Remap 2", "Remap 3", "Remap 4", "Quantize",
    "FM (from B)", "AM (from B)", "RM (from B)", "FM (Noise)", "FM (Sub)",
)
_DIST = (
    "Tube", "SoftClip", "HardClip", "Diode 1", "Diode 2", "Lin.Fold", "Sin Fold",
    "Zero-Square", "Downsample", "Asym", "Rectify", "X-Shaper", "X-Shaper (Asym)",
    "Sine Shaper", "Stomp Box", "Tape Sat.",
)

# Serum 1 VST parameter index. Serum 2 is converted onto the same curves.
_S1 = {
    "MasterVol": 0,
    "A Vol": 1,
    "A Octave": 3,
    "A Semi": 4,
    "A Fine": 5,
    "A Unison": 6,
    "A WTPos": 11,
    "B Vol": 14,
    "B Octave": 16,
    "B Semi": 17,
    "B Unison": 19,
    "B WTPos": 24,
    "Env1 Atk": 35,
    "Env1 Dec": 37,
    "Env1 Sus": 38,
    "Env1 Rel": 39,
    "Fil Type": 44,
    "Fil Cutoff": 45,
    "Fil Reso": 46,
    "Fil Driv": 47,
    "Env2 Atk": 51,
    "Env2 Dec": 53,
    "Env2 Rel": 55,
    "Verb Wet": 81,
    "VerbSize": 82,
    "VerbDecay": 83,
    "Dist_Wet": 96,
    "Dist_Drv": 97,
    "Dist_Mode": 99,
    "Dly_Wet": 124,
    "Dly_Feed": 132,
    "Dist Enable": 154,
    "Dly Enable": 158,
    "Rev Enable": 160,
    "WarpOscA": 168,
    "Osc A On": 212,
    "Osc B On": 213,
    "Filter On": 216,
}

_KIND = {
    "MasterVol": "pct",
    "A Vol": "pct",
    "A Octave": "oct",
    "A Semi": "semi",
    "A Fine": "cents",
    "A Unison": "voices",
    "A WTPos": "frame",
    "A WT": "text",
    "B Vol": "pct",
    "B Octave": "oct",
    "B Semi": "semi",
    "B Unison": "voices",
    "B WTPos": "frame",
    "B WT": "text",
    "Env1 Atk": "seconds",
    "Env1 Dec": "seconds",
    "Env1 Sus": "pct",
    "Env1 Rel": "seconds",
    "Fil Type": "filter",
    "Fil Cutoff": "hz",
    "Fil Reso": "pct",
    "Fil Driv": "pct",
    "Env2 Atk": "seconds",
    "Env2 Dec": "seconds",
    "Env2 Rel": "seconds",
    "Verb Wet": "pct",
    "VerbSize": "pct",
    "VerbDecay": "verb",
    "Dist_Wet": "pct",
    "Dist_Drv": "pct",
    "Dist_Mode": "dist",
    "Dly_Wet": "pct",
    "Dly_Feed": "pct",
    "Dist Enable": "on",
    "Dly Enable": "on",
    "Rev Enable": "on",
    "WarpOscA": "warp",
    "Osc A On": "on",
    "Osc B On": "on",
    "Filter On": "on",
    "OscA Level": "pct",
    "OscA Octave": "oct",
    "OscA Unison": "voices",
    "OscA Detune": "pct",
    "OscA Enable": "on",
    "OscA WT": "text",
    "OscB Level": "pct",
    "OscB Octave": "oct",
    "OscB Unison": "voices",
    "OscB Enable": "on",
    "OscB WT": "text",
    "OscC Level": "pct",
    "OscC Enable": "on",
    "OscC WT": "text",
    "Fil Enable": "on",
    "Env1 Attack": "seconds",
    "Env1 Decay": "seconds",
    "Env1 Sustain": "pct",
    "Env1 Release": "seconds",
    "Env2 Attack": "seconds",
    "Env2 Decay": "seconds",
    "Env2 Sustain": "pct",
    "Env2 Release": "seconds",
}

_SECTIONS = {
    "Serum": (
        (
            "oscillators",
            (
                "Osc A On", "A WT", "A Vol", "A Octave", "A Semi", "A Unison",
                "A WTPos", "WarpOscA", "Osc B On", "B Vol", "B Octave", "B Unison",
            ),
        ),
        (
            "filter and amp",
            (
                "Filter On", "Fil Type", "Fil Cutoff", "Fil Reso", "Fil Driv",
                "Env1 Atk", "Env1 Dec", "Env1 Sus", "Env1 Rel",
                "Env2 Atk", "Env2 Dec", "Env2 Rel",
            ),
        ),
        (
            "effects",
            (
                "MasterVol", "Dist Enable", "Dist_Mode", "Dist_Drv", "Dist_Wet",
                "Dly Enable", "Dly_Wet", "Dly_Feed", "Rev Enable", "Verb Wet",
                "VerbDecay", "VerbSize",
            ),
        ),
    ),
    "Serum 2": (
        (
            "oscillators",
            (
                "OscA Enable", "OscA WT", "OscA Level", "OscA Octave", "OscA Unison", "OscA Detune",
                "OscB Enable", "OscB WT", "OscB Level", "OscB Octave", "OscB Unison", "OscC Enable",
            ),
        ),
        (
            "filter and amp",
            (
                "Fil Enable", "Fil Type", "Fil Cutoff", "Fil Reso",
                "Env1 Attack", "Env1 Decay", "Env1 Sustain", "Env1 Release",
                "Env2 Attack", "Env2 Decay", "Env2 Sustain", "Env2 Release",
            ),
        ),
    ),
}

# Serum 2 writes only the knobs that differ from these defaults.
_S2_OSC = {"kParamVolume": 0.75, "kParamOctave": 0.0, "kParamUnison": 1.0, "kParamDetune": 0.2}
_S2_FIL = {"kParamEnable": 0.0, "kParamFreq": 1.0, "kParamReso": 10.0, "kParamType": "MgL12"}
_S2_ENV = {"kParamAttack": 0.005, "kParamDecay": 2.0, "kParamSustain": 1.0, "kParamRelease": 0.075}
_S2_FILTER_NAME = {
    "scream": "Scream LP",
    "screamlp": "Scream LP",
    "screambp": "Scream BP",
    "formantone": "Formant-I",
    "formanttwo": "Formant-II",
    "formantthree": "Formant-III",
    "formanti": "Formant-I",
    "formantii": "Formant-II",
    "formantiii": "Formant-III",
    "flangep": "Flg +",
    "flangen": "Flg -",
    "b12": "Band 12",
    "b24": "Band 24",
    "germanlp": "German LP",
    "frenchlp": "French LP",
}
_RE_S2_MG = re.compile(r"MgL(\d+)$")

_CACHE: list[dict] | None = None


def _shown(value: float) -> int | float:
    if abs(value - round(value)) < 1e-4:
        return int(round(value))
    return round(value, 4)


def _norm(raw: float) -> float:
    return round(min(1.0, max(0.0, float(raw))), 4)


def _indexed(value: float, divisors: tuple[int, ...]) -> int | None:
    for count in divisors:
        scaled = float(value) * count
        if abs(scaled - round(scaled)) < 0.02:
            return int(round(scaled))
    return None


def _change(name: str, norm: float, phys, unit: str) -> dict:
    return {"name": name, "norm": _norm(norm), "phys": phys, "unit": unit}


def decode(name: str, raw) -> dict | None:
    """One stored value to a set-change. Unknown menus are dropped."""
    kind = _KIND.get(name)
    if kind is None:
        return None
    if kind == "text" and isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        return {"name": name, "norm": 0.0, "phys": text, "unit": "enum"}
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return None
    if kind == "pct":
        return _change(name, number, _shown(number * 100.0), "%")
    if kind == "oct":
        # Nine detents, -4..4. Files sit near a step, not always exactly on it.
        octave = int(round(-4.0 + 8.0 * number))
        return _change(name, number, max(-4, min(4, octave)), "oct")
    if kind == "semi":
        return _change(name, number, _shown(-12.0 + 24.0 * number), "st")
    if kind == "cents":
        return _change(name, number, _shown(-100.0 + 200.0 * number), "cents")
    if kind == "voices":
        idx = _indexed(number, (15,))
        if idx is None:
            return None
        return _change(name, number, idx + 1, "voices")
    if kind == "frame":
        frame = int(round(1.0 + number * 255.0))
        return _change(name, number, min(256, max(1, frame)), "frame")
    if kind == "on":
        return _change(name, number, "on" if number >= 0.5 else "off", "enum")
    if kind == "hz":
        hz = 8.0 * ((22050.0 / 8.0) ** number)
        return _change(name, number, _shown(hz), "Hz")
    if kind == "seconds":
        return _change(name, number, _shown(32.0 * (number ** 5)), "s")
    if kind == "verb":
        return _change(name, number, _shown(0.8 + number * (12.0 - 0.8)), "s")
    if kind == "filter":
        idx = _indexed(number, (95, 89, 88))
        if idx is None or idx < 0 or idx >= len(_FILTER):
            return None
        return _change(name, number, _FILTER[idx], "enum")
    if kind == "warp":
        idx = _indexed(number, (23,))
        if idx is None or idx < 0 or idx >= len(_WARP):
            return None
        return _change(name, number, _WARP[idx], "enum")
    if kind == "dist":
        idx = _indexed(number, (15, 12))
        if idx is None or idx < 0 or idx >= len(_DIST):
            return None
        return _change(name, number, _DIST[idx], "enum")
    raise ValueError(kind)


def sections(record: dict) -> list[tuple[str, list[dict]]]:
    params = record.get("params") or {}
    groups = []
    for title, names in _SECTIONS.get(record.get("synth") or "", ()):
        changes = []
        for name in names:
            if name not in params:
                continue
            change = decode(name, params[name])
            if change is not None:
                changes.append(change)
        if len(changes) >= 4:
            groups.append((title, changes[:12]))
    return groups


def patches() -> list[dict]:
    """Committed extracts. Offline; parsed once per process."""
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


def _cstring(blob: bytes, offset: int, length: int) -> str:
    if offset + length > len(blob):
        return ""
    raw = blob[offset : offset + length].split(b"\x00", 1)[0]
    return raw.decode("utf-8", "replace").strip()


def _s1_record(path: Path, folder: str) -> dict:
    data = path.read_bytes()
    if data[8:12] != b"FPCh" or data[16:20] != b"XfsX":
        raise ValueError(f"{path} is not a Serum 1 preset")
    chunk_size = struct.unpack_from(">I", data, 56)[0]
    decoder = zlib.decompressobj()
    blob = decoder.decompress(data[60 : 60 + chunk_size]) + decoder.flush()
    if len(blob) < 0x3460 + 228 * 4:
        raise ValueError(f"{path} state is too small")
    values = struct.unpack_from("<228f", blob, 0x3460)
    params = {}
    for name, index in _S1.items():
        number = values[index]
        if number == number:
            params[name] = round(min(1.0, max(0.0, float(number))), 6)
    for name, offset in (("A WT", 0x3C08), ("B WT", 0x3E08)):
        text = _cstring(blob, offset, 512)
        if text:
            params[name] = text
    name = _cstring(blob, 0x4972, 32) or path.stem.strip()
    return {
        "synth": "Serum",
        "folder": folder,
        "name": name,
        "author": _cstring(blob, 0x49A0, 48),
        "menu": _cstring(blob, 0x49D0, 48),
        "file": f"{folder}/{path.name}",
        "params": params,
    }


def _cbor(data: bytes):
    def read(buf: bytes, index: int):
        major = buf[index] >> 5
        extra = buf[index] & 31
        index += 1
        if extra < 24:
            value = extra
        elif extra == 24:
            value = buf[index]
            index += 1
        elif extra == 25:
            value = struct.unpack_from(">H", buf, index)[0]
            index += 2
        elif extra == 26:
            value = struct.unpack_from(">I", buf, index)[0]
            index += 4
        elif extra == 27:
            value = struct.unpack_from(">Q", buf, index)[0]
            index += 8
        else:
            raise ValueError("unsupported CBOR length")
        if major == 0:
            return value, index
        if major == 1:
            return -1 - value, index
        if major == 2:
            return bytes(buf[index : index + value]), index + value
        if major == 3:
            return bytes(buf[index : index + value]).decode("utf-8", "replace"), index + value
        if major == 4:
            items = []
            for _ in range(value):
                item, index = read(buf, index)
                items.append(item)
            return items, index
        if major == 5:
            mapping = {}
            for _ in range(value):
                key, index = read(buf, index)
                item, index = read(buf, index)
                mapping[key] = item
            return mapping, index
        if major == 6:
            return read(buf, index)
        if major == 7:
            if extra == 20:
                return False, index
            if extra == 21:
                return True, index
            if extra == 22:
                return None, index
            if extra == 25:
                return struct.unpack_from(">e", buf, index - 2)[0], index
            if extra == 26:
                return struct.unpack_from(">f", buf, index - 4)[0], index
            if extra == 27:
                return struct.unpack_from(">d", buf, index - 8)[0], index
            return None, index
        raise ValueError(f"unsupported CBOR major {major}")

    obj, _end = read(data, 0)
    return obj


def _plain(module) -> dict:
    if not isinstance(module, dict):
        return {}
    params = module.get("plainParams")
    return params if isinstance(params, dict) else {}


def _s2_filter_value(token: str) -> float | None:
    """Serum 2 type token to a Serum 1 menu position.

    Tokens with no checked menu entry are omitted. A stored 0 would teach the
    wrong filter.
    """
    match = _RE_S2_MG.fullmatch(token.strip())
    if match:
        name = f"MG Low {match.group(1)}"
    else:
        name = _S2_FILTER_NAME.get(token.strip().lower().replace(" ", "").replace("-", ""))
    if name in _FILTER:
        return round(_FILTER.index(name) / 95.0, 6)
    return None


def _knob_from_seconds(seconds: float) -> float:
    """Inverse of 32 * n^5, clamped. Serum 2 stores the seconds."""
    if seconds <= 0:
        return 0.0
    return min(1.0, (seconds / 32.0) ** 0.2)


def _s2_record(path: Path, folder: str) -> dict:
    import compression.zstd as zstd

    data = path.read_bytes()
    if not data.startswith(b"XferJson\x00"):
        raise ValueError(f"{path} is not a Serum 2 preset")
    length = struct.unpack_from("<Q", data, 9)[0]
    meta = json.loads(data[17 : 17 + length])
    _raw_size, encoding = struct.unpack_from("<2I", data, 17 + length)
    if encoding != 2:
        raise ValueError(f"{path} payload encoding {encoding}")
    state = _cbor(zstd.decompress(data[17 + length + 8 :]))
    params = {}
    for index, label in ((0, "OscA"), (1, "OscB"), (2, "OscC")):
        module = state.get(f"Oscillator{index}") or {}
        plain = dict(_S2_OSC)
        plain.update(_plain(module))
        enable = plain.get("kParamEnable", 1.0 if index == 0 else 0.0)
        params[f"{label} Enable"] = 1.0 if float(enable) >= 0.5 else 0.0
        params[f"{label} Level"] = round(min(1.0, max(0.0, float(plain["kParamVolume"]))), 6)
        if label != "OscC":
            octave = int(round(float(plain["kParamOctave"])))
            params[f"{label} Octave"] = round((max(-4, min(4, octave)) + 4) / 8.0, 6)
            voices = int(round(float(plain["kParamUnison"])))
            params[f"{label} Unison"] = round((max(1, min(16, voices)) - 1) / 15.0, 6)
        if label == "OscA":
            params["OscA Detune"] = round(min(1.0, max(0.0, float(plain["kParamDetune"]))), 6)
        table = module.get(f"WTOsc{index}") if isinstance(module, dict) else None
        if isinstance(table, dict) and isinstance(table.get("relativePathToWT"), str):
            params[f"{label} WT"] = table["relativePathToWT"].strip()
    filt = dict(_S2_FIL)
    filt.update(_plain(state.get("VoiceFilter0")))
    params["Fil Enable"] = 1.0 if float(filt["kParamEnable"]) >= 0.5 else 0.0
    params["Fil Cutoff"] = round(min(1.0, max(0.0, float(filt["kParamFreq"]))), 6)
    params["Fil Reso"] = round(min(1.0, max(0.0, float(filt["kParamReso"]) / 100.0)), 6)
    fil_type = _s2_filter_value(str(filt["kParamType"]))
    if fil_type is not None:
        params["Fil Type"] = fil_type
    for index, label in ((0, "Env1"), (1, "Env2")):
        plain = dict(_S2_ENV)
        plain.update(_plain(state.get(f"Env{index}")))
        params[f"{label} Attack"] = round(_knob_from_seconds(float(plain["kParamAttack"])), 6)
        params[f"{label} Decay"] = round(_knob_from_seconds(float(plain["kParamDecay"])), 6)
        params[f"{label} Sustain"] = round(min(1.0, max(0.0, float(plain["kParamSustain"]))), 6)
        params[f"{label} Release"] = round(_knob_from_seconds(float(plain["kParamRelease"])), 6)
    return {
        "synth": "Serum 2",
        "folder": folder,
        "name": str(meta.get("presetName") or path.stem).strip(),
        "author": str(meta.get("presetAuthor") or "").strip(),
        "menu": ", ".join(str(tag) for tag in meta.get("tags") or [] if isinstance(tag, str)),
        "file": f"{folder}/{path.name}",
        "params": params,
    }


def records_from(root: Path) -> list[dict]:
    """Parse a folder of .fxp and .SerumPreset files. Skips audio."""
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        folder = path.parent.name
        if path.suffix.lower() == ".fxp":
            rows.append(_s1_record(path, folder))
        elif path.suffix == ".SerumPreset":
            rows.append(_s2_record(path, folder))
    rows.sort(key=lambda row: row["file"].lower())
    return rows


def write_records(rows: list[dict], dest: Path | None = None) -> Path:
    dest = dest or _ROOT
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return dest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract Serum preset parameters.")
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=_ROOT)
    args = parser.parse_args()
    extracted = records_from(args.source)
    write_records(extracted, args.out)
    print(f"wrote {len(extracted)} patches to {args.out}")
