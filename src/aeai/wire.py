"""Turn tool calls into the text the model is trained to emit, and parse it back."""

from __future__ import annotations

import json
import re

_FUNC = re.compile(r'<function name="([^"]+)">(.*?)</function>', re.DOTALL)
_PARAM = re.compile(r'<param name="([^"]+)">(.*?)</param>', re.DOTALL)


def _cdata(value: str) -> str:
    if any(ch in value for ch in "<>&\n"):
        safe = value.replace("]]>", "]]]]><![CDATA[>")
        return f"<![CDATA[{safe}]]>"
    return value


def _xml_value(value) -> str:
    if isinstance(value, str):
        return _cdata(value)
    return _cdata(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def calls_to_xml(calls: list[dict]) -> str:
    blocks = []
    for call in calls:
        parts = [f'<function name="{call["name"]}">']
        for key, value in call["arguments"].items():
            parts.append(f'<param name="{key}">{_xml_value(value)}</param>')
        parts.append("</function>")
        blocks.append("".join(parts))
    return "\n".join(blocks)


def calls_to_json(calls: list[dict]) -> str:
    return json.dumps({"calls": calls}, ensure_ascii=False, separators=(",", ":"))


def render_output(calls: list[dict], text: str, tool_format: str) -> str:
    text = (text or "").strip()
    if calls and text:
        body = calls_to_xml(calls) if tool_format == "minicpm5_xml" else calls_to_json(calls)
        return text + "\n" + body
    if calls:
        return calls_to_xml(calls) if tool_format == "minicpm5_xml" else calls_to_json(calls)
    return text


def _parse_value(raw: str):
    text = raw.strip()
    if text.startswith("<![CDATA[") and text.endswith("]]>"):
        text = text[9:-3]
    if text == "":
        return ""
    if text[0] in "[{":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    if text in ("true", "false", "null"):
        return {"true": True, "false": False, "null": None}[text]
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if re.fullmatch(r"-?\d+\.\d+", text):
        return float(text)
    return text


def parse_xml_calls(text: str) -> list[dict]:
    calls = []
    for name, body in _FUNC.findall(text or ""):
        arguments = {}
        for key, raw in _PARAM.findall(body):
            arguments[key] = _parse_value(raw)
        calls.append({"name": name, "arguments": arguments})
    return calls


def parse_json_calls(text: str) -> list[dict]:
    start = (text or "").find("{")
    end = (text or "").rfind("}")
    if start < 0 or end < start:
        return []
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    calls = payload.get("calls", [])
    return [
        {"name": item["name"], "arguments": dict(item.get("arguments") or {})}
        for item in calls
        if isinstance(item, dict) and "name" in item
    ]


def parse_calls(text: str, tool_format: str) -> list[dict]:
    if tool_format == "json_calls":
        return parse_json_calls(text)
    return parse_xml_calls(text)
