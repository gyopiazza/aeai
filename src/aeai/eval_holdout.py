"""Check that holdout sessions use a disjoint surface and that calls round-trip."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aeai.binding import Binding, decode_calls, same_actions
from aeai.canonical import CANONICAL_NAMES, CAPABILITIES

ROOT = Path(__file__).resolve().parents[2]


def _load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _tool_names(rows: list[dict]) -> set[str]:
    names = set()
    for row in rows:
        for tool in row["tools"]:
            names.add(tool["function"]["name"])
    return names


def _arg_keys(rows: list[dict]) -> set[str]:
    keys = set()
    for row in rows:
        for group in row["binding"]["keys"].values():
            keys.update(group.values())
        keys.add(row["binding"]["dispatcher_op_key"])
        keys.add(row["binding"]["dispatcher_payload_key"])
        keys.add(row["binding"]["target_key"])
        keys.add(row["binding"]["body_key"])
    return keys


def _visible_text(row: dict) -> str:
    chunks = []
    for turn in row["history"]:
        if "content" in turn:
            chunks.append(turn["content"])
    for tool in row["tools"]:
        chunks.append(tool["function"]["name"])
        chunks.append(tool["function"].get("description") or "")
        chunks.append(json.dumps(tool["function"].get("parameters") or {}))
    return "\n".join(chunks)


def check(processed: Path) -> dict:
    train = _load(processed / "train.jsonl")
    holdout = _load(processed / "holdout.jsonl")
    failures = []
    train_names = _tool_names(train)
    holdout_names = _tool_names(holdout)
    overlap = train_names & holdout_names
    if overlap:
        failures.append(f"tool names shared with holdout: {sorted(overlap)[:8]}")
    key_overlap = _arg_keys(train) & _arg_keys(holdout)
    if key_overlap:
        failures.append(f"argument keys shared with holdout: {sorted(key_overlap)[:8]}")
    canonical = set(CANONICAL_NAMES.values())
    leaked = holdout_names & canonical
    if leaked:
        failures.append(f"holdout used reference tool names: {sorted(leaked)[:8]}")
    bad_roundtrip = 0
    dotted = 0
    for split, rows in (("train", train), ("holdout", holdout)):
        for row in rows:
            binding = Binding.from_dict(row["binding"])
            try:
                decoded = decode_calls(binding, row["output"]["calls"]) if row["output"]["calls"] else []
            except Exception as exc:
                bad_roundtrip += 1
                if bad_roundtrip <= 3:
                    failures.append(f"decode error {row['id']}: {exc}")
                continue
            if row["output"]["calls"] and not same_actions(binding, row["target"], decoded):
                bad_roundtrip += 1
                if bad_roundtrip <= 5:
                    failures.append(f"round-trip mismatch {row['id']} target={row['target']} decoded={decoded}")
            if not row["output"]["calls"] and row["target"]:
                bad_roundtrip += 1
            text = _visible_text(row)
            for cap in CAPABILITIES:
                if cap in text:
                    dotted += 1
                    break
    if bad_roundtrip:
        failures.append(f"round-trip failures: {bad_roundtrip}")
    if dotted:
        failures.append(f"rows whose visible prompt contains a capability id: {dotted}")
    report = {
        "train": len(train),
        "holdout": len(holdout),
        "train_tools": len(train_names),
        "holdout_tools": len(holdout_names),
        "failures": failures,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Check holdout disjointness and call round-trips.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()
    report = check(args.data)
    print(json.dumps(report, indent=2))
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
