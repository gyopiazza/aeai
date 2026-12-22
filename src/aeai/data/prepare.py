"""Build train, val, and holdout JSONL from every source."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tomllib
from pathlib import Path

from aeai.binding import sample_binding
from aeai.compose import compose_episodes
from aeai.engineer import engineer_episodes
from aeai.groove import load_groove
from aeai.daw_episodes import load_daw_episodes
from aeai.render import render_episode
from aeai.repertoire import repertoire_episodes
from aeai.synth import bank_episodes, mix_episodes, music_episodes, plugin_episodes

ROOT = Path(__file__).resolve().parents[3]


def default_config() -> dict:
    return {
        "seed": 17,
        "bindings_per_episode": 3,
        "holdout_bindings": 2,
        "canonical_fraction": 0.08,
        "holdout_fraction": 0.10,
        "val_fraction": 0.05,
        "daw": True,
        "plugin_episodes": 800,
        "banks": True,
        "music_episodes": 0,
        "mix_episodes": 600,
        "repertoire_episodes": 800,
        "engineer_episodes": 500,
        "compose_episodes": 2400,
        "groove": True,
        "groove_train": 400,
        "groove_validation": 40,
        "groove_test": 40,
        "max_per_source": 0,
    }


def load_config(path: Path | None) -> dict:
    config = default_config()
    if path and path.exists():
        with path.open("rb") as handle:
            loaded = tomllib.load(handle)
        config.update(loaded)
    return config


def assign_split(episode_id: str, holdout_fraction: float, val_fraction: float) -> str:
    bucket = int(hashlib.sha256(episode_id.encode()).hexdigest()[:8], 16) % 10000
    if bucket < int(holdout_fraction * 10000):
        return "holdout"
    if bucket < int((holdout_fraction + val_fraction) * 10000):
        return "val"
    return "train"


def _cap(episodes: list[dict], limit: int) -> list[dict]:
    if limit and len(episodes) > limit:
        return episodes[:limit]
    return episodes


def collect_episodes(config: dict, root: Path) -> tuple[list[dict], list[str]]:
    notes = []
    episodes = []
    if config.get("daw", True):
        daw, skipped = load_daw_episodes(root / "data" / "raw" / "daw")
        notes.append(f"daw {len(daw)} skipped {skipped}")
        episodes.extend(_cap(daw, config["max_per_source"]))
    rng = random.Random(config["seed"])
    if config.get("plugin_episodes", 0):
        produced = plugin_episodes(rng, config["plugin_episodes"])
        episodes.extend(_cap(produced, config["max_per_source"]))
    if config.get("banks", True):
        produced = bank_episodes()
        notes.append(f"banks {len(produced)}")
        episodes.extend(_cap(produced, config["max_per_source"]))
    if config.get("music_episodes", 0):
        produced = music_episodes(rng, config["music_episodes"])
        episodes.extend(_cap(produced, config["max_per_source"]))
    if config.get("mix_episodes", 0):
        produced = mix_episodes(rng, config["mix_episodes"])
        episodes.extend(_cap(produced, config["max_per_source"]))
    if config.get("engineer_episodes", 0):
        produced = engineer_episodes(rng, config["engineer_episodes"])
        notes.append(f"engineer {len(produced)}")
        episodes.extend(_cap(produced, config["max_per_source"]))
    if config.get("compose_episodes", 0):
        produced = compose_episodes(rng, config["compose_episodes"])
        notes.append(f"compose {len(produced)}")
        episodes.extend(_cap(produced, config["max_per_source"]))
    if config.get("repertoire_episodes", 0):
        produced, note = repertoire_episodes(root / "data" / "cache", config["repertoire_episodes"])
        notes.append(note)
        episodes.extend(_cap(produced, config["max_per_source"]))
    if config.get("groove", True):
        groove, note = load_groove(
            root / "data" / "cache",
            {
                "train": config["groove_train"],
                "validation": config["groove_validation"],
                "test": config["groove_test"],
            },
        )
        notes.append(note)
        episodes.extend(_cap(groove, config["max_per_source"]))
    return episodes, notes


def build_rows(episodes: list[dict], config: dict) -> dict[str, list[dict]]:
    rows = {"train": [], "val": [], "holdout": []}
    for episode in episodes:
        split = episode.get("split_override") or assign_split(
            episode["id"], config["holdout_fraction"], config["val_fraction"]
        )
        episode["split"] = split
        pool = "holdout" if split == "holdout" else "train"
        copies = config["holdout_bindings"] if split == "holdout" else config["bindings_per_episode"]
        meter = tuple(episode.get("meter") or (4, 4))
        for index in range(copies):
            rng = random.Random(f"{config['seed']}:{episode['id']}:{index}")
            canonical = (
                pool == "train"
                and episode.get("note_kind") != "drum"
                and rng.random() < config["canonical_fraction"]
            )
            # Drum episodes stay off the reference map so the drum legend has to be read.
            binding = sample_binding(
                rng,
                pool=pool,
                note_kind=episode.get("note_kind") or "none",
                allow_phys=bool(episode.get("allow_phys")),
                preserve_time=bool(episode.get("preserve_time")),
                canonical=canonical,
                meter=meter,
            )
            rows[split].extend(render_episode(episode, binding, rng, index))
    return rows


def write_splits(rows: dict[str, list[dict]], out_dir: Path, notes: list[str], config: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": config["seed"],
        "notes": notes,
        "counts": {},
        "sources": {},
    }
    for split, items in rows.items():
        path = out_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        manifest["counts"][split] = len(items)
        by_source = {}
        for item in items:
            by_source[item["source"]] = by_source.get(item["source"], 0) + 1
        manifest["sources"][split] = by_source
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare AEAI training splits.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "prepare.toml")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--no-groove", action="store_true")
    parser.add_argument("--max-per-source", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config if args.config.exists() else None)
    if args.no_groove:
        config["groove"] = False
    if args.max_per_source is not None:
        config["max_per_source"] = args.max_per_source
    episodes, notes = collect_episodes(config, ROOT)
    rows = build_rows(episodes, config)
    manifest = write_splits(rows, args.out, notes, config)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
