"""Reference MCP binding.

One possible host schema. Training uses it for a small share of examples.
A live session can name and nest these same actions differently.
"""

from __future__ import annotations

import json
from pathlib import Path

CAPABILITIES = [
    "session.list_tracks",
    "session.list_devices",
    "plugin.params.find",
    "plugin.params.inspect",
    "plugin.params.set",
    "plugin.insert",
    "plugin.bypass",
    "plugin.automation.write",
    "clip.create",
    "clip.notes.write",
    "clip.notes.edit",
    "clip.clear",
    "track.gain",
    "track.pan",
    "track.mute",
    "track.solo",
    "track.send",
    "transport.set_tempo",
    "transport.set_meter",
    "session.report",
]

# Abstract argument key -> JSON type for the reference schema.
ARG_TYPES = {
    "track": "integer",
    "device": "integer",
    "query": "string",
    "changes": "array",
    "name": "string",
    "value": "number",
    "role": "string",
    "position": "integer",
    "bypass": "boolean",
    "points": "array",
    "beat": "number",
    "slot": "integer",
    "length_beats": "number",
    "mode": "string",
    "notes": "array",
    "pitch": "integer",
    "start": "number",
    "duration": "number",
    "velocity": "integer",
    "op": "string",
    "amount": "string",
    "db": "number",
    "pan": "number",
    "mute": "boolean",
    "solo": "boolean",
    "bus": "integer",
    "bpm": "number",
    "numerator": "integer",
    "denominator": "integer",
    "code": "string",
    "detail": "string",
    "bar": "integer",
}

CANONICAL_FIELDS = {
    "session.list_tracks": [],
    "session.list_devices": ["track"],
    "plugin.params.find": ["track", "device", "query"],
    "plugin.params.inspect": ["track", "device"],
    "plugin.params.set": ["track", "device", "changes"],
    "plugin.insert": ["track", "role", "position"],
    "plugin.bypass": ["track", "device", "bypass"],
    "plugin.automation.write": ["track", "device", "name", "points"],
    "clip.create": ["track", "slot", "length_beats"],
    "clip.notes.write": ["track", "slot", "mode", "notes"],
    "clip.notes.edit": ["track", "slot", "op", "amount"],
    "clip.clear": ["track", "slot"],
    "track.gain": ["track", "db"],
    "track.pan": ["track", "pan"],
    "track.mute": ["track", "mute"],
    "track.solo": ["track", "solo"],
    "track.send": ["track", "bus", "amount"],
    "transport.set_tempo": ["bpm"],
    "transport.set_meter": ["numerator", "denominator"],
    "session.report": ["code", "detail"],
}

CANONICAL_NAMES = {cap: cap.replace(".", "_") for cap in CAPABILITIES}

CANONICAL_DESCRIPTIONS = {
    "session.list_tracks": "List the tracks in this session.",
    "session.list_devices": "List devices on a track. track is the track number.",
    "plugin.params.find": "Find parameters on a plugin by a short keyword. track and device select the plugin. query is the keyword.",
    "plugin.params.inspect": "Read every parameter on a plugin. track and device select the plugin.",
    "plugin.params.set": "Set parameters on a plugin. changes is a list of objects with param (the plugin's exact control name) and value (normalized from 0 to 1).",
    "plugin.insert": "Insert a device. role is synth, eq, compressor, reverb, delay, saturator, limiter, or utility. position is the insert index.",
    "plugin.bypass": "Bypass or enable a device. bypass is true or false.",
    "plugin.automation.write": "Write automation. points is a list of objects with beat and value. value is normalized from 0 to 1. name is the plugin's exact control name.",
    "clip.create": "Create an empty clip. length_beats is the length in quarter notes.",
    "clip.notes.write": "Write notes into a clip. mode is replace or merge. notes is a list of objects with pitch (MIDI, C4 is 60), start_beat, duration_beats, and velocity (1 to 127). Drum reference: kick 36, snare 38, closed hat 42, open hat 46, clap 39.",
    "clip.notes.edit": "Edit the notes in a clip. op is quantize, transpose, humanize, or velocity. amount is a string: a division such as 1/16, a semitone count such as 3, a depth from 0 to 1, or a velocity multiplier such as 1.1.",
    "clip.clear": "Clear a clip.",
    "track.gain": "Set the track fader in dB. 0 is unity.",
    "track.pan": "Set pan. -1 is left, 0 is center, 1 is right.",
    "track.mute": "Mute a track. mute is true or false.",
    "track.solo": "Solo a track. solo is true or false.",
    "track.send": "Set a send. amount is from 0 to 1. bus is the return number.",
    "transport.set_tempo": "Set the tempo in beats per minute.",
    "transport.set_meter": "Set the time signature. numerator is the top number, denominator the bottom.",
    "session.report": "Report that the request cannot be done. code is a short token such as missing_control. detail is one short sentence.",
}


def _prop(key: str) -> dict:
    if key == "changes":
        return {
            "type": "array",
            "description": "Objects with param and value.",
            "items": {
                "type": "object",
                "properties": {
                    "param": {"type": "string"},
                    "value": {"type": "number"},
                },
                "required": ["param", "value"],
            },
        }
    if key == "points":
        return {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "beat": {"type": "number"},
                    "value": {"type": "number"},
                },
                "required": ["beat", "value"],
            },
        }
    if key == "notes":
        return {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "pitch": {"type": "integer"},
                    "start_beat": {"type": "number"},
                    "duration_beats": {"type": "number"},
                    "velocity": {"type": "integer"},
                },
                "required": ["pitch", "start_beat", "duration_beats", "velocity"],
            },
        }
    return {"type": ARG_TYPES[key]}


def openai_tool(name: str, description: str, fields: list[str], key_map: dict[str, str] | None = None) -> dict:
    key_map = key_map or {field: field for field in fields}
    properties = {}
    required = []
    for field in fields:
        surface = key_map[field]
        properties[surface] = _prop(field)
        required.append(surface)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def mcp_tool_from_openai(tool: dict) -> dict:
    fn = tool["function"]
    return {
        "name": fn["name"],
        "description": fn["description"],
        "inputSchema": fn["parameters"],
    }


def canonical_openai_tools() -> list[dict]:
    tools = []
    for cap in CAPABILITIES:
        fields = list(CANONICAL_FIELDS[cap])
        # Reference note and change objects use the names in the descriptions above.
        key_map = {field: field for field in fields}
        if cap == "plugin.params.set":
            key_map["name"] = "param"
        if cap == "clip.notes.write":
            key_map["start"] = "start_beat"
            key_map["duration"] = "duration_beats"
        tools.append(
            openai_tool(CANONICAL_NAMES[cap], CANONICAL_DESCRIPTIONS[cap], fields, key_map)
        )
    return tools


def canonical_mcp_document() -> dict:
    return {
        "jsonrpc": "2.0",
        "id": "tools/list",
        "result": {"tools": [mcp_tool_from_openai(tool) for tool in canonical_openai_tools()]},
    }


def schema_path() -> Path:
    return Path(__file__).resolve().parents[2] / "schemas" / "mcp" / "canonical.tools.json"


def write_canonical_schema(path: Path | None = None) -> Path:
    path = path or schema_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(canonical_mcp_document(), indent=2) + "\n", encoding="utf-8")
    return path
