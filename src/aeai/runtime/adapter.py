"""Connect a live MCP tool list to the model and parse the reply.

The adapter does not rename tools. The model is trained to use whatever
names and argument keys the session declares.
"""

from __future__ import annotations

from aeai.prompt import JSON_REPLY, SYSTEM
from aeai.wire import parse_calls


def mcp_to_openai(mcp_tools: list[dict]) -> list[dict]:
    tools = []
    for tool in mcp_tools:
        schema = tool.get("inputSchema") or tool.get("parameters") or {}
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description") or "",
                    "parameters": {
                        "type": "object",
                        "properties": schema.get("properties") or {},
                        "required": schema.get("required") or [],
                    },
                },
            }
        )
    return tools


def build_turn(user_text: str, mcp_tools: list[dict], tool_format: str = "minicpm5_xml") -> dict:
    system = SYSTEM
    if tool_format == "json_calls":
        system = system + "\n\n" + JSON_REPLY
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_text},
        ],
        "tools": mcp_to_openai(mcp_tools),
    }


def calls_to_mcp(calls: list[dict]) -> list[dict]:
    return [
        {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": call["name"], "arguments": call["arguments"]},
        }
        for call in calls
    ]


def parse_model_output(text: str, tool_format: str = "minicpm5_xml") -> list[dict]:
    return calls_to_mcp(parse_calls(text, tool_format))
