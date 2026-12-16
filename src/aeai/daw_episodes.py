"""Convert generated DAW episodes into abstract actions.

The musical and engineering decisions stay. Tool names from that pass are dropped
and assigned again at render time.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_HEADER = re.compile(r"\[([^\]]+)\]\s*(.*)", re.DOTALL)
_LOC = re.compile(r"(track|device|slot|clip)\s+(\d+)", re.IGNORECASE)


def _location(header: str) -> dict:
    context = {}
    for kind, number in _LOC.findall(header):
        key = "slot" if kind.lower() == "clip" else kind.lower()
        context[key] = int(number)
    return context


def _action_from_arguments(args: dict) -> dict | None:
    lists = [value for value in args.values() if isinstance(value, list)]
    strings = [value for value in args.values() if isinstance(value, str)]
    ints = [value for value in args.values() if isinstance(value, int) and not isinstance(value, bool)]
    if lists and lists[0] and isinstance(lists[0][0], dict) and "pitch" in lists[0][0]:
        notes = []
        for item in lists[0]:
            notes.append(
                {
                    "pitch": int(item["pitch"]),
                    "start": round(float(item["start_beat"]), 4),
                    "duration": round(float(item["duration_beats"]), 4),
                    "velocity": int(item["velocity"]),
                }
            )
        if len(ints) < 2 or not notes:
            return None
        return {
            "capability": "clip.notes.write",
            "args": {"track": ints[0], "slot": ints[1], "mode": "replace", "notes": notes},
        }
    if lists:
        changes = []
        for item in lists[0]:
            if not isinstance(item, dict):
                return None
            name = next((value for value in item.values() if isinstance(value, str)), None)
            number = next(
                (value for value in item.values() if isinstance(value, (int, float)) and not isinstance(value, bool)),
                None,
            )
            if name is None or number is None:
                return None
            changes.append({"name": name, "norm": round(float(number), 4)})
        if len(ints) < 2 or not changes:
            return None
        return {
            "capability": "plugin.params.set",
            "args": {"track": ints[0], "device": ints[1], "changes": changes},
        }
    if strings and len(ints) >= 2:
        return {
            "capability": "plugin.params.find",
            "args": {"track": ints[0], "device": ints[1], "query": strings[0]},
        }
    if len(ints) >= 2 and not strings and not lists:
        return {
            "capability": "plugin.params.inspect",
            "args": {"track": ints[0], "device": ints[1]},
        }
    return None


def _params_from_payload(payload: dict) -> dict:
    if isinstance(payload.get("parameters"), dict):
        source = payload["parameters"]
    elif isinstance(payload.get("matches"), dict):
        source = payload["matches"]
    else:
        source = {}
    clean = {}
    for name, entry in source.items():
        if isinstance(entry, dict) and "value" in entry:
            clean[name] = {
                "value": entry["value"],
                "display": entry.get("display", ""),
                "range": entry.get("range", ""),
            }
    return clean


def episode_from_record(record: dict, episode_id: str) -> dict | None:
    messages = record.get("messages") or []
    user = next((message for message in messages if message.get("role") == "user"), None)
    if not user:
        return None
    content = user.get("content") or ""
    match = _HEADER.match(content)
    if match:
        request = match.group(2).strip()
        context = _location(match.group(1))
    else:
        request = content.strip()
        context = {}
    turns = []
    index = messages.index(user) + 1
    while index < len(messages):
        message = messages[index]
        if message.get("role") == "assistant" and message.get("tool_calls"):
            actions = []
            for call in message["tool_calls"]:
                try:
                    args = json.loads(call["function"]["arguments"])
                except (KeyError, json.JSONDecodeError):
                    return None
                action = _action_from_arguments(args)
                if action is None:
                    return None
                actions.append(action)
            observations = []
            index += 1
            while index < len(messages) and messages[index].get("role") == "tool":
                try:
                    payload = json.loads(messages[index]["content"])
                except json.JSONDecodeError:
                    return None
                observations.append({"type": "params", "params": _params_from_payload(payload)})
                index += 1
            turns.append({"actions": actions, "observations": observations, "text": ""})
            continue
        if message.get("role") == "assistant":
            text = (message.get("content") or "").strip()
            if not text:
                return None
            turns.append(
                {
                    "actions": [],
                    "observations": [],
                    "text": text[:160],
                    "code": "missing_control",
                }
            )
            index += 1
            continue
        return None
    if not turns or not request:
        return None
    note_kind = "none"
    for turn in turns:
        for action in turn["actions"]:
            if action["capability"] == "clip.notes.write":
                note_kind = "tonal"
    return {
        "id": episode_id,
        "source": "daw",
        "request": request,
        "context": context,
        "turns": turns,
        "meter": [4, 4],
        "tempo": None,
        "note_kind": note_kind,
        "allow_phys": False,
        "preserve_time": False,
        "split_override": None,
    }


def _direct_episode(record: dict, episode_id: str) -> dict | None:
    request = record.get("request")
    turns = record.get("turns")
    if not isinstance(request, str) or not request.strip() or not isinstance(turns, list) or not turns:
        return None
    kind = record.get("note_kind") or "none"
    if kind not in ("tonal", "drum", "none"):
        return None
    for turn in turns:
        if not isinstance(turn, dict) or not isinstance(turn.get("actions", []), list):
            return None
        for action in turn.get("actions") or []:
            if not isinstance(action, dict) or "capability" not in action or "args" not in action:
                return None
    tempo = record.get("tempo")
    if tempo is not None and not isinstance(tempo, (int, float)):
        return None
    meter = record.get("meter") or [4, 4]
    if not isinstance(meter, list) or len(meter) != 2:
        return None
    return {
        "id": record.get("id") or episode_id,
        "source": "daw",
        "request": request.strip(),
        "context": record.get("context") if isinstance(record.get("context"), dict) else {},
        "turns": turns,
        "meter": meter,
        "tempo": tempo,
        "note_kind": kind,
        "allow_phys": bool(record.get("allow_phys")),
        "preserve_time": bool(record.get("preserve_time")),
        "split_override": record.get("split_override"),
    }


def load_daw_episodes(directory: Path) -> tuple[list[dict], int]:
    episodes = []
    skipped = 0
    path = directory / "daw_mcp_train.jsonl"
    if not path.exists():
        return episodes, skipped
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            episode_id = f"daw-{index:04d}"
            if "turns" in record:
                episode = _direct_episode(record, episode_id)
            else:
                episode = episode_from_record(record, episode_id)
            if episode is None:
                skipped += 1
            else:
                episodes.append(episode)
    return episodes, skipped
