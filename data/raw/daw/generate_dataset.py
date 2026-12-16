import os
import sys
import json
import uuid
import time
import random
import subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mock_vst_parameter_map import DSP_ARCHETYPES, build_realistic_mock_device

BASE = os.path.dirname(os.path.abspath(__file__))
SEED_FILE = os.path.join(BASE, "seed_prompts.json")
STATE_FILE = os.path.join(BASE, "progress_state.json")
OUTPUT_FILE = os.path.join(BASE, "daw_mcp_train.jsonl")

# Synonymous MCP tool & property names randomized per episode so the 2B model
# learns to read the live MCP schema rather than overfitting to fixed key names.
SCHEMA_VARIANTS = {
    "search_tool_names": ["plugin_search_params", "search_device_params", "find_vst_parameters"],
    "set_tool_names": ["set_parameters", "apply_plugin_changes", "update_device_params"],
    "midi_tool_names": ["edit_midi_clip", "write_midi_notes", "set_clip_notes"],
    "track_keys": ["track", "track_id", "channel"],
    "device_keys": ["device", "slot", "device_index"],
    "search_keys": ["search", "query", "keyword"],
    "clip_keys": ["clip", "clip_index", "slot"],
    "param_keys": ["param", "name", "parameter"],
    "val_keys": ["value", "val", "normalized_value"],
}

# Maps DSP concepts to multiple search keywords (from direct to broad fallback)
SEARCH_SYNONYMS = {
    "cutoff": ["cutoff", "freq", "vcf", "lpf", "filt"],
    "resonance": ["res", "q", "emphasis", "vcf"],
    "filter": ["filt", "vcf", "lpf", "hpf", "freq"],
    "envelope": ["env", "att", "dec", "sus", "rel", "vca", "vcf"],
    "oscillator": ["osc", "vco", "wave", "shape", "detune", "spread"],
    "lfo": ["lfo", "mod", "vib", "rate"],
    "compression": ["thresh", "ratio", "att", "rel", "comp", "knee", "makeup"],
    "eq": ["freq", "gain", "q", "band", "shelf", "cut", "hpf", "lpf"],
    "reverb": ["decay", "rt60", "size", "damp", "predelay", "mix", "wet"],
    "delay": ["time", "sync", "div", "feedback", "regen", "ping", "mix"],
    "saturation": ["drive", "sat", "mode", "color", "tilt", "trim", "mix"],
    "limiter": ["thresh", "ceiling", "rel", "gain"],
}

# A follow-up search may use one of these only when it is a substring of the
# control's real name. The set call then copies a name the search returned.
SEARCH_KEYWORDS = sorted(
    {word for words in SEARCH_SYNONYMS.values() for word in words}
    | {
        "attack", "release", "sustain", "decay", "feedback", "emphasis", "resonance",
        "cutoff", "filter", "frequency", "gain", "threshold", "ratio", "makeup",
        "ceiling", "drive", "mix", "wet", "time", "sync", "ping", "wave", "detune",
        "noise", "glide", "slope", "shelf", "band", "predelay", "size", "damp",
        "tone", "color", "knee", "output", "trim", "level", "semi", "coarse",
        "porta", "unison", "spread", "shape", "width",
    },
    key=len,
    reverse=True,
)

# Negative seeds name features these devices do not have. Host them on a real
# archetype so the teacher can refuse instead of the script crashing.
ARCHETYPE_HOST = {
    "sidechain": "compressor",
    "convolution": "reverb",
    "convolution_reverb": "reverb",
    "spectral": "parametric_eq",
    "spectral_edit": "parametric_eq",
    "wavetable": "subtractive_synth",
    "wavetable_osc": "subtractive_synth",
    "wavetable_synth": "subtractive_synth",
    "mpe": "subtractive_synth",
    "granular": "delay",
    "mid_side": "parametric_eq",
    "multiband": "compressor",
    "multiband_compressor": "compressor",
    "arpeggiator": "subtractive_synth",
    "arp": "subtractive_synth",
    "sampler": "subtractive_synth",
    "fm_synth": "subtractive_synth",
    "pitch_correction": "parametric_eq",
    "automation": "subtractive_synth",
    "modulation": "subtractive_synth",
    "resampling": "saturator",
    "step_sequencer": "subtractive_synth",
    "midi_fx": "subtractive_synth",
    "missing_feature": "subtractive_synth",
}

TEACHER_SYSTEM_PROMPT = (
    "You are a silent DAW actuator. Translate musical and audio engineering requests into MCP tool calls. "
    "Always search for relevant plugin parameters first using targeted DSP keywords (e.g., 'cutoff', 'env', 'ratio', 'freq'), "
    "emitting parallel search calls when multiple parameter groups are needed. If a keyword returns empty results, "
    "broaden or try a synonymous DSP term. Map the inspected device's exact parameter names, display values, and "
    "curve hints (linear/log/exp/stepped) into normalized 0.0-1.0 values. Terminate immediately after the final "
    "tool call without conversational prose, unless a requested control is genuinely missing from the device."
)


def build_randomized_mcp_env():
    """Generates a valid MCP tool schema + key mapping for a single training episode."""
    names = {
        "search_fn": random.choice(SCHEMA_VARIANTS["search_tool_names"]),
        "set_fn": random.choice(SCHEMA_VARIANTS["set_tool_names"]),
        "midi_fn": random.choice(SCHEMA_VARIANTS["midi_tool_names"]),
        "track": random.choice(SCHEMA_VARIANTS["track_keys"]),
        "device": random.choice(SCHEMA_VARIANTS["device_keys"]),
        "search": random.choice(SCHEMA_VARIANTS["search_keys"]),
        "clip": random.choice(SCHEMA_VARIANTS["clip_keys"]),
        "param": random.choice(SCHEMA_VARIANTS["param_keys"]),
        "val": random.choice(SCHEMA_VARIANTS["val_keys"]),
    }

    tools = [
        {
            "type": "function",
            "function": {
                "name": names["search_fn"],
                "description": "Searches a plugin's parameters by case-insensitive keyword (e.g., 'cutoff', 'env', 'ratio', 'freq').",
                "parameters": {
                    "type": "object",
                    "properties": {
                        names["track"]: {"type": "integer"},
                        names["device"]: {"type": "integer"},
                        names["search"]: {"type": "string", "description": "DSP keyword filter."}
                    },
                    "required": [names["track"], names["device"], names["search"]]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": names["set_fn"],
                "description": "Batch-updates normalized parameter values (0.0 to 1.0) on a plugin.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        names["track"]: {"type": "integer"},
                        names["device"]: {"type": "integer"},
                        "updates": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    names["param"]: {"type": "string"},
                                    names["val"]: {"type": "number"}
                                },
                                "required": [names["param"], names["val"]]
                            }
                        }
                    },
                    "required": [names["track"], names["device"], "updates"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": names["midi_fn"],
                "description": "Writes or replaces MIDI notes in a clip using beat offsets.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        names["track"]: {"type": "integer"},
                        names["clip"]: {"type": "integer"},
                        "notes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "pitch": {"type": "integer"},
                                    "start_beat": {"type": "number"},
                                    "duration_beats": {"type": "number"},
                                    "velocity": {"type": "integer"}
                                },
                                "required": ["pitch", "start_beat", "duration_beats", "velocity"]
                            }
                        }
                    },
                    "required": [names["track"], names["clip"], "notes"]
                }
            }
        }
    ]
    return tools, names


def resolve_archetype(name):
    if name in DSP_ARCHETYPES:
        return name
    return ARCHETYPE_HOST.get(name, "subtractive_synth")


def keyword_for(param_name, tried):
    """Longest plain DSP word that this control's name actually contains."""
    lowered = param_name.lower()
    for word in SEARCH_KEYWORDS:
        if word not in tried and word in lowered:
            return word
    return None


def string_field(obj):
    for value in obj.values():
        if isinstance(value, str):
            return value
    return None


def list_field(obj):
    for value in obj.values():
        if isinstance(value, list):
            return value
    return None


def match_names(payload):
    matches = payload.get("matches") or payload.get("parameters") or {}
    if isinstance(matches, dict):
        return set(matches)
    return set()


def filter_mock_params(mock_params, query):
    """Simulates case-insensitive substring parameter search on a VST plugin."""
    q = query.lower().strip()
    if not q:
        subset = dict(list(mock_params.items())[:10])
        return {"matches": subset, "truncated": True, "total_params": len(mock_params)}
    matched = {k: v for k, v in mock_params.items() if q in k.lower()}
    return {"matches": matched, "truncated": False, "total_params": len(mock_params)}


def call_grok_cli(prompt_text, model="grok-4.7", effort="low"):
    """Invokes local Grok CLI in headless mode with explicit model and reasoning effort."""
    cmd = [
        "grok",
        "-p", prompt_text,
        "-m", model,            # Explicitly locks the teacher model ID
        "--effort", effort,     # Supported values: none, minimal, low, medium, high, xhigh, max
        "--output-format", "plain",
        "--tools", "",
        "--no-memory",
        "--no-plan",
        "--no-subagents",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    raw = res.stdout.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:]).strip()
    return raw


def load_or_generate_seeds(target_batches=12):
    """Loads existing seed_prompts.json or generates new batches via Grok CLI."""
    seeds = []
    if os.path.exists(SEED_FILE):
        with open(SEED_FILE, "r", encoding="utf-8") as f:
            seeds = json.load(f)
        print(f"Loaded {len(seeds)} existing seed prompts from {SEED_FILE}.")

    existing_batches = len(seeds) // 45
    if existing_batches >= target_batches:
        return seeds

    seed_prompt = """
Generate 50 realistic, varied electronic music production & mixing commands across these 4 categories:

1. "device_edit" (22 items): Specific sound-design or mixing goals targeting one of:
   ["subtractive_synth", "parametric_eq", "compressor", "reverb", "delay", "saturator", "limiter"].
   Include perceptual and technical cues: e.g., "carve out 250Hz boxiness on this pad", "dial in a snappy acid bass pluck with high resonance", "add punchy parallel-style drum compression with slow attack", "set a dotted-eighth dub delay with warm feedback", "tame harsh 4kHz sibilance", "warm up the sub with soft tape saturation".
2. "compound_edit" (10 items): Multi-parameter sound-design transformations on one device (e.g., "turn this saw patch into a lush ambient pad with slow attack, long release, and subtle detune", "shape a tight vocal compressor with fast attack, 4:1 ratio, and +3dB makeup gain").
3. "midi_edit" (10 items): Electronic music MIDI clip creation (e.g., rolling 16th-note trance/techno basslines, syncopated house chords, trap hi-hat patterns, dorian lead melodies, minor 9th neo-soul progressions).
4. "negative_case" (8 items): Commands asking for a control that may be absent on a stripped-down plugin (e.g., asking for sidechain, unison detune, ping-pong stereo mode, or pre-delay when the mock device omits it).

Return ONLY valid raw JSON with no markdown or commentary:
{"prompts": [{"category": "...", "archetype": "...", "prompt": "..."}]}
"""
    for b in range(existing_batches, target_batches):
        print(f"Generating seed prompt batch {b + 1}/{target_batches}...")
        try:
            data = json.loads(call_grok_cli(seed_prompt, effort="low"))
            new_items = data.get("prompts", [])
            seeds.extend(new_items)
            with open(SEED_FILE, "w", encoding="utf-8") as f:
                json.dump(seeds, f, indent=2)
            print(f"Saved {len(seeds)} total seed prompts to {SEED_FILE}.")
        except Exception as e:
            print(f"Seed batch error: {e}")
            time.sleep(3)

    return seeds


def append_search(messages, names, track_num, device_num, query, mock_params):
    payload = filter_mock_params(mock_params, query)
    call_id = f"call_{uuid.uuid4().hex[:12]}"
    messages.append({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {
                "name": names["search_fn"],
                "arguments": json.dumps({
                    names["track"]: track_num,
                    names["device"]: device_num,
                    names["search"]: query,
                }),
            },
        }],
    })
    messages.append({
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps(payload),
    })
    return set(payload["matches"])


def run_device_episode(seed_item):
    archetype = resolve_archetype(seed_item.get("archetype", "subtractive_synth"))
    user_prompt = seed_item["prompt"]
    mock_params = build_realistic_mock_device(archetype)
    tools, names = build_randomized_mcp_env()

    track_num = random.randint(1, 16)
    device_num = random.randint(0, 4)

    # Ask Grok for both search terms AND parameter updates in one headless call,
    # then reconstruct the multi-turn search -> inspect -> set trajectory cleanly.
    cli_prompt = f"""
You are a silent DAW actuator. Given a user request and a mock VST plugin's full parameter list:
1. Choose 1 to 3 concise lowercase DSP search keywords (like "cutoff", "env", "ratio", "freq", "decay", "mix") that a user-facing search tool would query to discover the needed parameters.
2. Decide the exact parameter updates using ONLY parameter names present in `parameters`, computing accurate normalized 0.0-1.0 values from `display` and `range` curve hints.
3. If the plugin lacks the control needed for the request, set "action" to "refuse" with a one-sentence reason. Refuse when the request needs sidechain, an impulse response, a wavetable, spectral editing, MPE, or freeze. Do not substitute a different control.

Return ONLY raw JSON with no markdown:
{{
  "search_queries": ["kw1", "kw2"],
  "action": "set_parameters" | "refuse",
  "updates": [{{"param": "<exact_name>", "value": <0.0-1.0>}}],
  "reason": "<only if refuse>"
}}

User request: {user_prompt}
Plugin ({archetype}) parameters: {json.dumps(mock_params)}
"""
    decision = json.loads(call_grok_cli(cli_prompt, effort="low"))
    queries = []
    for query in decision.get("search_queries", []):
        text = str(query).strip().lower()
        if text and text not in queries:
            queries.append(text)
        if len(queries) == 3:
            break
    if not queries:
        queries = ["freq"]

    messages = [
        {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
        {"role": "user", "content": f"[Track {track_num}, Device {device_num}] {user_prompt}"}
    ]

    # First turn: the teacher's own searches, in parallel.
    search_tool_calls = []
    search_tool_responses = []
    visible = set()
    tried = set(queries)
    for query in queries:
        payload = filter_mock_params(mock_params, query)
        visible |= set(payload["matches"])
        call_id = f"call_{uuid.uuid4().hex[:12]}"
        search_tool_calls.append({
            "id": call_id,
            "type": "function",
            "function": {
                "name": names["search_fn"],
                "arguments": json.dumps({
                    names["track"]: track_num,
                    names["device"]: device_num,
                    names["search"]: query,
                }),
            },
        })
        search_tool_responses.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(payload),
        })
    messages.append({"role": "assistant", "content": "", "tool_calls": search_tool_calls})
    messages.extend(search_tool_responses)

    # A control may be set only after a search result has shown its exact name.
    if decision.get("action") == "set_parameters":
        raw_updates = decision.get("updates", [])
        if not raw_updates:
            return None
        pending = []
        for upd in raw_updates:
            param_name = upd.get("param")
            try:
                value = float(upd.get("value", -1))
            except (TypeError, ValueError):
                continue
            if param_name not in mock_params or not (0.0 <= value <= 1.0):
                continue
            pending.append((param_name, round(value, 4)))
        if not pending:
            return None

        # One recovery search per still-hidden control, using a DSP word that
        # really occurs in that control's name. Anything still hidden is dropped.
        for param_name, _value in pending:
            if param_name in visible:
                continue
            query = keyword_for(param_name, tried)
            if query is None:
                continue
            tried.add(query)
            visible |= append_search(messages, names, track_num, device_num, query, mock_params)

        formatted_updates = [
            {names["param"]: param_name, names["val"]: value}
            for param_name, value in pending
            if param_name in visible
        ]
        if not formatted_updates:
            return None

        set_id = f"call_{uuid.uuid4().hex[:12]}"
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": set_id,
                "type": "function",
                "function": {
                    "name": names["set_fn"],
                    "arguments": json.dumps({
                        names["track"]: track_num,
                        names["device"]: device_num,
                        "updates": formatted_updates,
                    }),
                },
            }],
        })
    elif decision.get("action") == "refuse":
        reason = decision.get("reason", "").strip()
        if not reason or len(reason) > 160:
            return None
        messages.append({"role": "assistant", "content": reason})
    else:
        return None

    return {"tools": tools, "messages": messages}


def repair_record(record):
    """Drop parameter writes whose names never appeared in a search result.

    MIDI writes and refusals are unchanged. Saved episodes do not still hold
    the full plugin, so a missing name cannot be recovered with a new search.
    """
    messages = []
    visible = set()
    changed = False
    for message in record.get("messages") or []:
        if message.get("role") == "tool":
            try:
                payload = json.loads(message.get("content") or "{}")
            except json.JSONDecodeError:
                payload = {}
            visible |= match_names(payload)
            messages.append(message)
            continue
        calls = message.get("tool_calls") or []
        if message.get("role") == "assistant" and calls:
            try:
                args = json.loads(calls[0]["function"]["arguments"])
            except (KeyError, json.JSONDecodeError):
                return None
            updates = list_field(args)
            if updates and isinstance(updates[0], dict) and "pitch" not in updates[0]:
                kept = [item for item in updates if string_field(item) in visible]
                if len(kept) != len(updates):
                    changed = True
                if not kept:
                    return None
                for key, value in list(args.items()):
                    if isinstance(value, list):
                        args[key] = kept
                calls[0]["function"]["arguments"] = json.dumps(args)
                message = dict(message, tool_calls=calls)
        messages.append(message)
    if not changed:
        return record
    repaired = dict(record)
    repaired["messages"] = messages
    return repaired


def repair_output_file():
    if not os.path.exists(OUTPUT_FILE):
        return
    kept_lines = []
    dropped = 0
    trimmed = 0
    with open(OUTPUT_FILE, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            original = json.loads(line)
            repaired = repair_record(original)
            if repaired is None:
                dropped += 1
                continue
            if repaired is not original:
                trimmed += 1
            kept_lines.append(json.dumps(repaired, ensure_ascii=False))
    with open(OUTPUT_FILE, "w", encoding="utf-8") as handle:
        for line in kept_lines:
            handle.write(line + "\n")
    print(f"Repaired {OUTPUT_FILE}: kept {len(kept_lines)}, trimmed {trimmed}, dropped {dropped}.")


def run_midi_episode(seed_item):
    user_prompt = seed_item["prompt"]
    tools, names = build_randomized_mcp_env()
    track_num = random.randint(1, 16)
    clip_num = random.randint(0, 7)

    cli_prompt = f"""
You are a silent DAW MIDI generator. Convert the user's musical request into MIDI notes using beat offsets (0.0 = beat 1 of bar 1, 4.0 = beat 1 of bar 2).
Return ONLY raw JSON with no markdown:
{{"notes": [{{"pitch": <0-127>, "start_beat": <float>, "duration_beats": <float>, "velocity": <1-127>}}]}}

User request: {user_prompt}
"""
    data = json.loads(call_grok_cli(cli_prompt, effort="low"))
    notes = data.get("notes", [])
    if not notes:
        return None
    for n in notes:
        if not (0 <= int(n["pitch"]) <= 127 and 1 <= int(n["velocity"]) <= 127 and float(n["duration_beats"]) > 0):
            return None

    midi_id = f"call_{uuid.uuid4().hex[:12]}"
    messages = [
        {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
        {"role": "user", "content": f"[Track {track_num}, Clip {clip_num}] {user_prompt}"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": midi_id,
                "type": "function",
                "function": {
                    "name": names["midi_fn"],
                    "arguments": json.dumps({
                        names["track"]: track_num,
                        names["clip"]: clip_num,
                        "notes": notes
                    })
                }
            }]
        }
    ]
    return {"tools": tools, "messages": messages}


if __name__ == "__main__":
    # 1. Generate/load ~600 seed prompts (12 batches x ~50 prompts)
    seeds = load_or_generate_seeds(target_batches=20)

    # 2. Multiply dataset by rolling out each seed prompt 3 times against different
    #    randomized VST layouts & randomized MCP schema names (~1,800 total attempts)
    PASSES_PER_SEED = 3
    total_tasks = len(seeds) * PASSES_PER_SEED

    start_idx = 0
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as sf:
            start_idx = json.load(sf).get("next_idx", 0)
        print(f"Resuming from task index {start_idx}/{total_tasks}...")

    repair_output_file()

    saved_this_run = 0
    with open(OUTPUT_FILE, "a", encoding="utf-8") as fout:
        for idx in range(start_idx, total_tasks):
            seed_item = seeds[idx % len(seeds)]
            try:
                if seed_item.get("category") == "midi_edit":
                    episode = run_midi_episode(seed_item)
                else:
                    episode = run_device_episode(seed_item)

                if episode:
                    fout.write(json.dumps(episode) + "\n")
                    fout.flush()
                    saved_this_run += 1
                    print(f"[{idx + 1}/{total_tasks}] Saved (#{saved_this_run} this session)")
                else:
                    print(f"[{idx + 1}/{total_tasks}] Rejected by verification gate")
            except Exception as e:
                print(f"[{idx + 1}/{total_tasks}] Error: {e}")
                time.sleep(3)

            # Save checkpoint after every item so Ctrl+C never loses progress
            with open(STATE_FILE, "w", encoding="utf-8") as sf:
                json.dump({"next_idx": idx + 1}, sf)

    print(f"Finished! Added {saved_this_run} verified trajectories to {OUTPUT_FILE}.")
