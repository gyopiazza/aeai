"""Render an abstract episode through a session binding into training rows."""

from __future__ import annotations

import json
import random

from aeai.binding import Binding, encode_actions, manifest_tools
from aeai.canonical import CAPABILITIES
from aeai.prompt import SYSTEM


def render_observation(obs: dict, binding: Binding) -> dict:
    kind = obs.get("type")
    if kind == "params":
        params = obs.get("params") or {}
        if binding.response_layout == "list":
            body = [{"name": name, **fields} for name, fields in params.items()]
        else:
            body = params
        return {binding.response_key: body}
    if kind == "tracks":
        return {"tracks": obs["tracks"]}
    if kind == "devices":
        return {"devices": obs["devices"]}
    if kind == "ok":
        return {"ok": True, "detail": obs.get("detail", "")}
    if kind == "raw":
        return obs["payload"]
    return obs


def _context_line(episode: dict, rng: random.Random) -> str:
    ctx = episode.get("context") or {}
    track = ctx.get("track")
    device = ctx.get("device")
    slot = ctx.get("slot")
    style = rng.randrange(3)
    parts = []
    if style == 0:
        if track is not None:
            parts.append(f"Track {track}.")
        if device is not None:
            parts.append(f"Device {device}.")
        if slot is not None:
            parts.append(f"Clip {slot}.")
    elif style == 1:
        bits = []
        if track is not None:
            bits.append(f"t={track}")
        if device is not None:
            bits.append(f"device={device}")
        if slot is not None:
            bits.append(f"clip={slot}")
        if bits:
            parts.append(" ".join(bits) + ".")
    else:
        if track is not None and device is not None:
            parts.append(f"Working on track {track}, plugin {device}.")
        elif track is not None:
            parts.append(f"Working on track {track}.")
        if slot is not None:
            parts.append(f"Clip slot {slot}.")
    tempo = episode.get("tempo")
    if tempo:
        parts.append(f"Tempo {tempo}.")
    meter = episode.get("meter")
    if meter:
        parts.append(f"Meter {meter[0]}/{meter[1]}.")
    prefetch = ctx.get("prefetch")
    if prefetch:
        parts.append("Parameters: " + json.dumps(prefetch, ensure_ascii=False) + ".")
    parts.append("Request: " + episode["request"])
    return " ".join(parts)


def _realize(turn: dict, binding: Binding) -> tuple[list[dict], str, list[dict]]:
    if turn.get("actions"):
        return encode_actions(binding, turn["actions"]), "", turn["actions"]
    text = (turn.get("text") or "").strip()
    if text and binding.use_report:
        action = {
            "capability": "session.report",
            "args": {"code": turn.get("code") or "missing_control", "detail": text[:160]},
        }
        return encode_actions(binding, [action]), "", [action]
    return [], text, []


def _include_caps(episode: dict, binding: Binding, rng: random.Random) -> list[str]:
    used = []
    refusal = False
    for turn in episode["turns"]:
        for action in turn.get("actions") or []:
            if action["capability"] not in used:
                used.append(action["capability"])
        if not turn.get("actions") and turn.get("text"):
            refusal = True
    if refusal and binding.use_report and "session.report" not in used:
        used.append("session.report")
    pool = [cap for cap in CAPABILITIES if cap not in used and cap != "session.report"]
    extras = rng.sample(pool, k=min(len(pool), rng.randint(1, 3))) if pool else []
    return used + extras


def render_episode(episode: dict, binding: Binding, rng: random.Random, binding_index: int) -> list[dict]:
    include = _include_caps(episode, binding, rng)
    if not include:
        include = ["session.report"]
    tools = manifest_tools(binding, include, rng)
    user = _context_line(episode, rng)
    rows = []
    history = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]
    for turn_index, turn in enumerate(episode["turns"]):
        calls, text, target = _realize(turn, binding)
        row = {
            "id": f"{episode['id']}-b{binding_index}-t{turn_index}",
            "episode_id": episode["id"],
            "source": episode["source"],
            "split": episode["split"],
            "tools": tools,
            "history": history,
            "output": {"calls": calls, "text": text},
            "target": target,
            "binding": binding.to_dict(),
        }
        rows.append(row)
        history = history + [{"role": "assistant", "calls": calls, "text": text}]
        observations = turn.get("observations") or []
        if observations:
            blocks = []
            for obs in observations:
                payload = json.dumps(render_observation(obs, binding), ensure_ascii=False)
                blocks.append("<tool_response>\n" + payload + "\n</tool_response>")
            history = history + [{"role": "user", "content": "\n".join(blocks)}]
    return rows
