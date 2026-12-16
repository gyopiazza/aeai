"""Session bindings.

A binding is one way a host might name and nest the same capabilities.
Train and holdout draw names and keys from disjoint pools.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from aeai.canonical import (
    CANONICAL_DESCRIPTIONS,
    CANONICAL_FIELDS,
    CANONICAL_NAMES,
    CAPABILITIES,
)

GM_DRUMS = {
    "kick": 36,
    "snare": 38,
    "closed_hat": 42,
    "open_hat": 46,
    "clap": 39,
    "rim": 37,
    "tom_lo": 45,
    "tom_mid": 47,
    "tom_hi": 50,
    "ride": 51,
    "crash": 49,
}

# Pitches that are not General MIDI drum notes. Holdout sessions use this rack.
HOLDOUT_DRUMS = {
    "kick": 12,
    "snare": 13,
    "closed_hat": 14,
    "open_hat": 15,
    "clap": 16,
    "rim": 17,
    "tom_lo": 18,
    "tom_mid": 19,
    "tom_hi": 20,
    "ride": 21,
    "crash": 22,
}

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

TRAIN_TOOL_ALIASES = {
    "session.list_tracks": ["list_tracks", "show_channels", "get_lanes"],
    "session.list_devices": ["list_devices", "show_inserts", "get_plugins"],
    "plugin.params.find": ["find_params", "search_controls", "query_plugin"],
    "plugin.params.inspect": ["inspect_plugin", "read_device", "dump_controls"],
    "plugin.params.set": ["set_params", "apply_controls", "write_knobs"],
    "plugin.insert": ["insert_device", "add_plugin", "load_device"],
    "plugin.bypass": ["set_bypass", "bypass_device", "toggle_bypass"],
    "plugin.automation.write": ["write_automation", "set_curve", "draw_automation"],
    "clip.create": ["create_clip", "new_clip", "make_clip"],
    "clip.notes.write": ["write_notes", "set_notes", "put_events"],
    "clip.notes.edit": ["edit_notes", "transform_clip", "change_notes"],
    "clip.clear": ["clear_clip", "empty_clip", "wipe_clip"],
    "track.gain": ["set_gain", "move_fader", "set_volume"],
    "track.pan": ["set_pan", "pan_track", "set_balance"],
    "track.mute": ["set_mute", "mute_track", "silence_track"],
    "track.solo": ["set_solo", "solo_track", "isolate_track"],
    "track.send": ["set_send", "send_level", "set_aux"],
    "transport.set_tempo": ["set_tempo", "set_bpm", "change_tempo"],
    "transport.set_meter": ["set_meter", "set_signature", "set_time_sig"],
    "session.report": ["report_status", "cannot_do", "report_block"],
}

HOLDOUT_TOOL_ALIASES = {
    "session.list_tracks": ["enumerate_strips", "scan_rows", "fetch_decks"],
    "session.list_devices": ["enumerate_racks", "scan_modules", "fetch_boxes"],
    "plugin.params.find": ["probe_knobs", "lookup_ctrls", "scan_labels"],
    "plugin.params.inspect": ["snapshot_box", "read_module", "dump_rack"],
    "plugin.params.set": ["commit_tweaks", "push_levels", "store_readings"],
    "plugin.insert": ["mount_module", "attach_box", "place_rack"],
    "plugin.bypass": ["skip_module", "offline_box", "flag_bypass"],
    "plugin.automation.write": ["store_knots", "plot_nodes", "save_envelope"],
    "clip.create": ["open_cell", "spawn_phrase", "alloc_pattern"],
    "clip.notes.write": ["store_hits", "commit_score", "place_tones"],
    "clip.notes.edit": ["reshape_cell", "retouch_phrase", "modify_pattern"],
    "clip.clear": ["blank_cell", "reset_phrase", "drop_pattern"],
    "track.gain": ["trim_strip", "ride_fader", "set_decibel"],
    "track.pan": ["place_stereo", "set_width_pos", "aim_strip"],
    "track.mute": ["cut_strip", "flag_silence", "suppress_row"],
    "track.solo": ["flag_isolate", "only_strip", "focus_row"],
    "track.send": ["feed_aux", "level_return", "push_bus"],
    "transport.set_tempo": ["set_pulses", "store_tempo_bpm", "fix_pulse"],
    "transport.set_meter": ["set_bar_shape", "store_division", "fix_meter"],
    "session.report": ["flag_outcome", "store_blocker", "note_failure"],
}

TRAIN_KEYS = {
    "track": ["track", "track_id", "channel", "ch", "lane"],
    "device": ["device", "device_index", "plugin", "unit", "fx_slot"],
    "query": ["query", "search", "keyword", "q"],
    "changes": ["updates", "edits", "knobs", "changes"],
    "name": ["param", "control", "pname"],
    "value": ["value", "val", "amount_n", "norm"],
    "role": ["role", "kind", "device_role"],
    "position": ["position", "index", "at_index"],
    "bypass": ["bypass", "bypassed", "is_bypass"],
    "points": ["points", "breakpoints", "curve"],
    "beat": ["beat", "at_beat", "when"],
    "slot": ["clip", "clip_index", "slot"],
    "length_beats": ["length_beats", "clip_length", "span_beats"],
    "mode": ["mode", "write_mode", "how"],
    "notes": ["notes", "events", "note_list"],
    "pitch": ["pitch", "note", "key_num"],
    "start": ["start_beat", "start", "t0"],
    "duration": ["duration_beats", "duration", "length"],
    "velocity": ["velocity", "vel", "dyn"],
    "op": ["op", "edit", "action"],
    "amount": ["amount", "amt", "size"],
    "db": ["db", "gain_db", "fader_db"],
    "pan": ["pan", "balance", "lr"],
    "mute": ["mute", "muted"],
    "solo": ["solo", "soloed"],
    "bus": ["bus", "send_id", "return_id"],
    "bpm": ["bpm", "tempo"],
    "numerator": ["numerator", "beats_per_bar", "num"],
    "denominator": ["denominator", "beat_unit", "den"],
    "code": ["code", "status", "reason_code"],
    "detail": ["detail", "message", "why"],
    "bar": ["bar", "measure"],
    "target": ["target", "on", "loc"],
    "body": ["body", "data", "payload"],
    "dispatcher_op": ["op_name", "do", "cmd"],
    "dispatcher_payload": ["args", "with_args", "input"],
}

HOLDOUT_KEYS = {
    "track": ["strip", "row", "voice", "part", "deck"],
    "device": ["insert", "fx", "module", "rack", "box"],
    "query": ["probe", "lookup", "term", "hint"],
    "changes": ["writes", "deltas", "tweaks", "mods"],
    "name": ["ctrl", "knob", "label"],
    "value": ["level", "set_to", "reading"],
    "role": ["family", "class", "job"],
    "position": ["place", "order", "rank"],
    "bypass": ["skip", "off_line", "wet_bypass"],
    "points": ["nodes", "knots", "env_steps"],
    "beat": ["pulse", "pos", "at_pos"],
    "slot": ["cell", "pattern", "phrase"],
    "length_beats": ["span", "hold_for", "phrase_len"],
    "mode": ["policy", "merge_mode", "apply_as"],
    "notes": ["tones", "hits", "score"],
    "pitch": ["pc", "midi_key", "nn"],
    "start": ["onset", "from_beat", "in_at"],
    "duration": ["gate", "hold", "dur"],
    "velocity": ["force", "strike", "accent"],
    "op": ["verb", "transform", "edit_op"],
    "amount": ["mag", "count", "degrees"],
    "db": ["decibel", "trim", "fader"],
    "pan": ["width_pos", "stereo_pos", "left_right"],
    "mute": ["silence", "cut_track"],
    "solo": ["isolate", "only_this"],
    "bus": ["aux", "fx_bus", "return_bus"],
    "bpm": ["tempo_bpm", "pulses"],
    "numerator": ["top", "bar_beats"],
    "denominator": ["bottom", "division"],
    "code": ["flag", "outcome"],
    "detail": ["info", "note_text"],
    "bar": ["bar_no", "bar_index"],
    "target": ["where", "dest", "focus"],
    "body": ["fields", "bag", "content"],
    "dispatcher_op": ["call", "which", "use"],
    "dispatcher_payload": ["packet", "blob", "rest"],
}

TRAIN_EDIT_OPS = {
    "quantize": "quantize",
    "transpose": "transpose",
    "humanize": "humanize",
    "velocity": "velocity",
}
HOLDOUT_EDIT_OPS = {
    "quantize": "snap_grid",
    "transpose": "move_semi",
    "humanize": "vary_feel",
    "velocity": "scale_strike",
}

TRAIN_MODE = {"replace": "replace", "merge": "merge"}
HOLDOUT_MODE = {"replace": "overwrite", "merge": "append"}

TRAIN_DEVICE_ROLES = {
    "synth": "synth",
    "eq": "eq",
    "compressor": "compressor",
    "reverb": "reverb",
    "delay": "delay",
    "saturator": "saturator",
    "limiter": "limiter",
    "utility": "utility",
}
HOLDOUT_DEVICE_ROLES = {
    "synth": "tone_src",
    "eq": "eq_bank",
    "compressor": "dyn_unit",
    "reverb": "room_fx",
    "delay": "echo_fx",
    "saturator": "dirt_fx",
    "limiter": "peak_cap",
    "utility": "util_fx",
}

TRAIN_DRUM_TOKENS = {role: role for role in GM_DRUMS}
HOLDOUT_DRUM_TOKENS = {
    "kick": "bd",
    "snare": "sd",
    "closed_hat": "chh",
    "open_hat": "ohh",
    "clap": "cp",
    "rim": "rs",
    "tom_lo": "lt",
    "tom_mid": "mt",
    "tom_hi": "ht",
    "ride": "rd",
    "crash": "cr",
}

TRAIN_REPORT_CODE = {"missing_control": "missing_control"}
HOLDOUT_REPORT_CODE = {"missing_control": "no_control"}

LOCATION_FIELDS = ("track", "device", "slot")

DISTRACTORS = {
    "train": [
        ("zoom_ui", "Set the plugin window zoom percent.", {"percent": "integer"}),
        ("ui_theme", "Set the editor theme name.", {"theme": "string"}),
    ],
    "holdout": [
        ("ho_zoom", "Set the plugin window zoom percent.", {"pct": "integer"}),
        ("ho_skin", "Set the editor theme name.", {"skin": "string"}),
    ],
}


def pitch_name(pitch: int) -> str:
    return f"{NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"


def parse_pitch_name(name: str) -> int:
    letter = name[0]
    sharp = name[1] == "#" if len(name) > 1 and name[1] == "#" else False
    octave = int(name[2:] if sharp else name[1:])
    pc = NOTE_NAMES.index(letter + ("#" if sharp else ""))
    return (octave + 1) * 12 + pc


def pool_maps(pool: str) -> dict:
    if pool == "holdout":
        return {
            "tools": HOLDOUT_TOOL_ALIASES,
            "keys": HOLDOUT_KEYS,
            "edit": HOLDOUT_EDIT_OPS,
            "mode": HOLDOUT_MODE,
            "roles": HOLDOUT_DEVICE_ROLES,
            "drums": HOLDOUT_DRUMS,
            "drum_tokens": HOLDOUT_DRUM_TOKENS,
            "report": HOLDOUT_REPORT_CODE,
            "prefix": "ho",
        }
    return {
        "tools": TRAIN_TOOL_ALIASES,
        "keys": TRAIN_KEYS,
        "edit": TRAIN_EDIT_OPS,
        "mode": TRAIN_MODE,
        "roles": TRAIN_DEVICE_ROLES,
        "drums": GM_DRUMS,
        "drum_tokens": TRAIN_DRUM_TOKENS,
        "report": TRAIN_REPORT_CODE,
        "prefix": "tr",
    }


@dataclass
class Binding:
    pool: str
    shape: str
    value_codec: str
    pitch_codec: str
    time_codec: str
    vel_codec: str
    flag_codec: str
    meter_num: int
    meter_den: int
    remap_drums: bool
    use_report: bool
    tool_for: dict = field(default_factory=dict)
    keys: dict = field(default_factory=dict)
    op_alias: dict = field(default_factory=dict)
    edit_op: dict = field(default_factory=dict)
    mode_token: dict = field(default_factory=dict)
    device_role: dict = field(default_factory=dict)
    drum_legend: dict = field(default_factory=dict)
    drum_token: dict = field(default_factory=dict)
    report_code: dict = field(default_factory=dict)
    response_layout: str = "dict"
    response_key: str = "matches"
    dispatcher_tool: str = ""
    dispatcher_op_key: str = "op_name"
    dispatcher_payload_key: str = "args"
    target_key: str = "target"
    body_key: str = "body"
    canonical: bool = False

    def to_dict(self) -> dict:
        return {
            "pool": self.pool,
            "shape": self.shape,
            "value_codec": self.value_codec,
            "pitch_codec": self.pitch_codec,
            "time_codec": self.time_codec,
            "vel_codec": self.vel_codec,
            "flag_codec": self.flag_codec,
            "meter_num": self.meter_num,
            "meter_den": self.meter_den,
            "remap_drums": self.remap_drums,
            "use_report": self.use_report,
            "tool_for": self.tool_for,
            "keys": self.keys,
            "op_alias": self.op_alias,
            "edit_op": self.edit_op,
            "mode_token": self.mode_token,
            "device_role": self.device_role,
            "drum_legend": self.drum_legend,
            "drum_token": self.drum_token,
            "report_code": self.report_code,
            "response_layout": self.response_layout,
            "response_key": self.response_key,
            "dispatcher_tool": self.dispatcher_tool,
            "dispatcher_op_key": self.dispatcher_op_key,
            "dispatcher_payload_key": self.dispatcher_payload_key,
            "target_key": self.target_key,
            "body_key": self.body_key,
            "canonical": self.canonical,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Binding":
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**known)


def _pick(rng: random.Random, options: list[str], used: set[str], prefix: str) -> str:
    choices = [item for item in options if item not in used]
    if choices and rng.random() > 0.25:
        name = rng.choice(choices)
    else:
        name = f"{prefix}_{rng.randrange(16**4):04x}"
        while name in used:
            name = f"{prefix}_{rng.randrange(16**5):05x}"
    used.add(name)
    return name


def _key_map(rng: random.Random, table: dict) -> dict[str, str]:
    chosen = {}
    used = set()
    for abstract, options in table.items():
        options = [item for item in options if item not in used] or options
        name = rng.choice(options)
        used.add(name)
        chosen[abstract] = name
    return chosen


def sample_binding(
    rng: random.Random,
    *,
    pool: str,
    note_kind: str,
    allow_phys: bool,
    preserve_time: bool,
    canonical: bool = False,
    meter: tuple[int, int] = (4, 4),
    use_report: bool | None = None,
) -> Binding:
    if canonical:
        return _canonical_binding(meter, use_report if use_report is not None else False)
    maps = pool_maps(pool)
    used_names: set[str] = set()
    tool_for = {
        cap: _pick(rng, maps["tools"][cap], used_names, maps["prefix"]) for cap in CAPABILITIES
    }
    keys = {cap: {} for cap in CAPABILITIES}
    shared = _key_map(rng, maps["keys"])
    for cap, fields in CANONICAL_FIELDS.items():
        for abstract in fields:
            keys[cap][abstract] = shared[abstract]
        if cap == "plugin.params.set":
            keys[cap]["name"] = shared["name"]
            keys[cap]["value"] = shared["value"]
        if cap == "plugin.automation.write":
            keys[cap]["beat"] = shared["beat"]
            keys[cap]["value"] = shared["value"]
        if cap == "clip.notes.write":
            for extra in ("pitch", "start", "duration", "velocity", "bar", "beat"):
                keys[cap][extra] = shared[extra]
    if note_kind == "drum":
        pitch_codec = rng.choice(["role", "midi"])
    elif note_kind == "tonal":
        pitch_codec = rng.choice(["midi", "notename"])
    else:
        pitch_codec = "midi"
    binding = Binding(
        pool=pool,
        shape=rng.choices(["split", "batched", "nested", "dispatcher"], weights=[35, 30, 20, 15])[0],
        value_codec="phys" if allow_phys and rng.random() < 0.45 else "norm",
        pitch_codec=pitch_codec,
        time_codec="beats" if preserve_time or rng.random() < 0.55 else "barbeat",
        vel_codec=rng.choice(["midi", "unit"]),
        flag_codec=rng.choice(["bool", "bit"]),
        meter_num=meter[0],
        meter_den=meter[1],
        remap_drums=note_kind == "drum",
        use_report=bool(rng.random() < 0.7) if use_report is None else use_report,
        tool_for=tool_for,
        keys=keys,
        op_alias={cap: _pick(rng, [], used_names, maps["prefix"]) for cap in CAPABILITIES},
        edit_op=dict(maps["edit"]),
        mode_token=dict(maps["mode"]),
        device_role=dict(maps["roles"]),
        drum_legend=dict(maps["drums"]),
        drum_token=dict(maps["drum_tokens"]),
        report_code=dict(maps["report"]),
        response_layout=rng.choice(["dict", "list"]),
        response_key=rng.choice(["matches", "hits", "params"] if pool == "train" else ["found", "rows", "items"]),
        dispatcher_tool=_pick(rng, ["do", "call_op", "perform"] if pool == "train" else ["invoke", "exec_op", "run_op"], used_names, maps["prefix"]),
        dispatcher_op_key=shared["dispatcher_op"],
        dispatcher_payload_key=shared["dispatcher_payload"],
        target_key=shared["target"],
        body_key=shared["body"],
    )
    # Dispatcher op key must not collide with an inner edit-op key.
    if binding.dispatcher_op_key == binding.keys["clip.notes.edit"].get("op"):
        binding.dispatcher_op_key = shared["cmd"] if False else f"{maps['prefix']}_which"
    return binding


def _canonical_binding(meter: tuple[int, int], use_report: bool) -> Binding:
    keys = {cap: {} for cap in CAPABILITIES}
    for cap, fields in CANONICAL_FIELDS.items():
        for abstract in fields:
            keys[cap][abstract] = abstract
    keys["plugin.params.set"]["name"] = "param"
    keys["plugin.params.set"]["value"] = "value"
    keys["plugin.automation.write"]["beat"] = "beat"
    keys["plugin.automation.write"]["value"] = "value"
    keys["clip.notes.write"]["pitch"] = "pitch"
    keys["clip.notes.write"]["start"] = "start_beat"
    keys["clip.notes.write"]["duration"] = "duration_beats"
    keys["clip.notes.write"]["velocity"] = "velocity"
    keys["clip.notes.write"]["bar"] = "bar"
    keys["clip.notes.write"]["beat"] = "beat"
    return Binding(
        pool="train",
        shape="batched",
        value_codec="norm",
        pitch_codec="midi",
        time_codec="beats",
        vel_codec="midi",
        flag_codec="bool",
        meter_num=meter[0],
        meter_den=meter[1],
        remap_drums=True,
        use_report=use_report,
        tool_for=dict(CANONICAL_NAMES),
        keys=keys,
        op_alias={cap: cap.replace(".", "_") for cap in CAPABILITIES},
        edit_op=dict(TRAIN_EDIT_OPS),
        mode_token=dict(TRAIN_MODE),
        device_role=dict(TRAIN_DEVICE_ROLES),
        drum_legend=dict(GM_DRUMS),
        drum_token=dict(TRAIN_DRUM_TOKENS),
        report_code=dict(TRAIN_REPORT_CODE),
        response_layout="dict",
        response_key="matches",
        dispatcher_tool="perform_action",
        dispatcher_op_key="op_name",
        dispatcher_payload_key="args",
        target_key="target",
        body_key="body",
        canonical=True,
    )


def _flag(value: bool, codec: str):
    if codec == "bit":
        return 1 if value else 0
    return bool(value)


def _unflag(value) -> bool:
    if isinstance(value, str):
        return value.lower() in ("true", "1", "yes")
    return bool(value)


def _encode_amount(op: str, amount) -> str:
    if op == "quantize":
        return str(amount)
    if isinstance(amount, float):
        text = f"{amount:.4f}".rstrip("0").rstrip(".")
        return text or "0"
    return str(amount)


def _decode_amount(op: str, amount):
    text = str(amount)
    if op == "quantize":
        return text
    if "." in text:
        return float(text)
    return int(text)


def _encode_note(note: dict, binding: Binding) -> dict:
    keys = binding.keys["clip.notes.write"]
    pitch = int(note["pitch"])
    role = note.get("role")
    encoded = {}
    if binding.pitch_codec == "role":
        if not role:
            raise KeyError("role codec requires note.role")
        encoded[keys["pitch"]] = binding.drum_token[role]
    elif binding.pitch_codec == "notename":
        encoded[keys["pitch"]] = pitch_name(pitch)
    else:
        if role and binding.remap_drums:
            encoded[keys["pitch"]] = int(binding.drum_legend[role])
        else:
            encoded[keys["pitch"]] = pitch
    start = round(float(note["start"]), 4)
    if binding.time_codec == "barbeat":
        bar_len = binding.meter_num * 4 / binding.meter_den
        bar_index = int(start / bar_len + 1e-9)
        encoded[keys["bar"]] = bar_index + 1
        encoded[keys["beat"]] = round(start - bar_index * bar_len + 1, 4)
    else:
        encoded[keys["start"]] = start
    encoded[keys["duration"]] = round(float(note["duration"]), 4)
    velocity = int(note["velocity"])
    if binding.vel_codec == "unit":
        encoded[keys["velocity"]] = round(velocity / 127, 4)
    else:
        encoded[keys["velocity"]] = velocity
    return encoded


def _decode_note(raw: dict, binding: Binding) -> dict:
    keys = binding.keys["clip.notes.write"]
    if binding.pitch_codec == "role":
        token = raw[keys["pitch"]]
        inverse = {token: role for role, token in binding.drum_token.items()}
        role = inverse[token]
        pitch = GM_DRUMS[role]
    elif binding.pitch_codec == "notename":
        role = None
        pitch = parse_pitch_name(str(raw[keys["pitch"]]))
    else:
        surface_pitch = int(raw[keys["pitch"]])
        inverse_legend = {pitch: role for role, pitch in binding.drum_legend.items()}
        if binding.remap_drums and surface_pitch in inverse_legend:
            role = inverse_legend[surface_pitch]
            pitch = GM_DRUMS[role]
        else:
            role = None
            pitch = surface_pitch
    if binding.time_codec == "barbeat":
        bar_len = binding.meter_num * 4 / binding.meter_den
        start = round((int(raw[keys["bar"]]) - 1) * bar_len + (float(raw[keys["beat"]]) - 1), 4)
    else:
        start = round(float(raw[keys["start"]]), 4)
    velocity_raw = raw[keys["velocity"]]
    if binding.vel_codec == "unit":
        velocity = int(round(float(velocity_raw) * 127))
    else:
        velocity = int(velocity_raw)
    note = {
        "pitch": pitch,
        "start": start,
        "duration": round(float(raw[keys["duration"]]), 4),
        "velocity": velocity,
    }
    if role:
        note["role"] = role
    return note


def _param_value(change: dict, binding: Binding):
    if binding.value_codec == "phys" and "phys" in change:
        phys = change["phys"]
        if isinstance(phys, float):
            return round(phys, 2)
        return phys
    return round(float(change["norm"]), 4)


def _flat_args(binding: Binding, action: dict) -> dict:
    cap = action["capability"]
    args = action["args"]
    keys = binding.keys[cap]
    out = {}
    if "track" in args:
        out[keys["track"]] = int(args["track"])
    if "device" in args:
        out[keys["device"]] = int(args["device"])
    if "slot" in args:
        out[keys["slot"]] = int(args["slot"])
    if cap == "plugin.params.find":
        out[keys["query"]] = args["query"]
    elif cap == "plugin.params.set":
        out[keys["changes"]] = [
            {keys["name"]: change["name"], keys["value"]: _param_value(change, binding)}
            for change in args["changes"]
        ]
    elif cap == "plugin.insert":
        out[keys["role"]] = binding.device_role[args["role"]]
        out[keys["position"]] = int(args["position"])
    elif cap == "plugin.bypass":
        out[keys["bypass"]] = _flag(args["bypass"], binding.flag_codec)
    elif cap == "plugin.automation.write":
        out[keys["name"]] = args["name"]
        out[keys["points"]] = [
            {keys["beat"]: round(float(point["beat"]), 4), keys["value"]: _param_value(point, binding)}
            for point in args["points"]
        ]
    elif cap == "clip.create":
        out[keys["length_beats"]] = round(float(args["length_beats"]), 4)
    elif cap == "clip.notes.write":
        out[keys["mode"]] = binding.mode_token[args.get("mode", "replace")]
        out[keys["notes"]] = [_encode_note(note, binding) for note in args["notes"]]
    elif cap == "clip.notes.edit":
        out[keys["op"]] = binding.edit_op[args["op"]]
        out[keys["amount"]] = _encode_amount(args["op"], args["amount"])
    elif cap == "track.gain":
        out[keys["db"]] = round(float(args["db"]), 2)
    elif cap == "track.pan":
        out[keys["pan"]] = round(float(args["pan"]), 4)
    elif cap == "track.mute":
        out[keys["mute"]] = _flag(args["mute"], binding.flag_codec)
    elif cap == "track.solo":
        out[keys["solo"]] = _flag(args["solo"], binding.flag_codec)
    elif cap == "track.send":
        out[keys["bus"]] = int(args["bus"])
        out[keys["amount"]] = round(float(args["amount"]), 4)
    elif cap == "transport.set_tempo":
        out[keys["bpm"]] = round(float(args["bpm"]), 2)
    elif cap == "transport.set_meter":
        out[keys["numerator"]] = int(args["numerator"])
        out[keys["denominator"]] = int(args["denominator"])
    elif cap == "session.report":
        inverse = {surface: code for code, surface in binding.report_code.items()}
        code = args["code"]
        out[keys["code"]] = binding.report_code.get(code, code)
        out[keys["detail"]] = args.get("detail", "")
        out["_inverse_unused"] = inverse  # removed below
        out.pop("_inverse_unused")
    return out


def _split_calls(binding: Binding, action: dict) -> list[dict]:
    cap = action["capability"]
    tool = binding.tool_for[cap]
    keys = binding.keys[cap]
    flat = _flat_args(binding, action)
    if cap == "plugin.params.set":
        calls = []
        for change in action["args"]["changes"]:
            arguments = {
                keys["track"]: int(action["args"]["track"]),
                keys["device"]: int(action["args"]["device"]),
                keys["name"]: change["name"],
                keys["value"]: _param_value(change, binding),
            }
            calls.append({"name": tool, "arguments": arguments})
        return calls
    if cap == "clip.notes.write":
        calls = []
        for note in action["args"]["notes"]:
            arguments = {
                keys["track"]: int(action["args"]["track"]),
                keys["slot"]: int(action["args"]["slot"]),
                keys["mode"]: binding.mode_token[action["args"].get("mode", "replace")],
            }
            arguments.update(_encode_note(note, binding))
            calls.append({"name": tool, "arguments": arguments})
        return calls
    return [{"name": tool, "arguments": flat}]


def _wrap_nested(binding: Binding, cap: str, flat: dict) -> dict:
    keys = binding.keys[cap]
    location_keys = {keys[name] for name in LOCATION_FIELDS if name in keys}
    target = {}
    body = {}
    for key, value in flat.items():
        if key in location_keys:
            target[key] = value
        else:
            body[key] = value
    return {binding.target_key: target, binding.body_key: body}


def encode_actions(binding: Binding, actions: list[dict]) -> list[dict]:
    calls = []
    for action in actions:
        cap = action["capability"]
        if binding.shape == "dispatcher":
            flat = _flat_args(binding, action)
            calls.append(
                {
                    "name": binding.dispatcher_tool,
                    "arguments": {
                        binding.dispatcher_op_key: binding.op_alias[cap],
                        binding.dispatcher_payload_key: flat,
                    },
                }
            )
        elif binding.shape == "nested":
            flat = _flat_args(binding, action)
            calls.append({"name": binding.tool_for[cap], "arguments": _wrap_nested(binding, cap, flat)})
        elif binding.shape == "split":
            calls.extend(_split_calls(binding, action))
        else:
            calls.append({"name": binding.tool_for[cap], "arguments": _flat_args(binding, action)})
    return calls


def _cap_from_tool(binding: Binding, name: str) -> str | None:
    for cap, tool in binding.tool_for.items():
        if tool == name:
            return cap
    return None


def _unwrap(binding: Binding, cap: str, arguments: dict) -> dict:
    if binding.shape == "nested":
        target = arguments.get(binding.target_key) or {}
        body = arguments.get(binding.body_key) or {}
        flat = dict(target)
        flat.update(body)
        return flat
    return arguments


def _decode_flat(binding: Binding, cap: str, flat: dict) -> dict:
    keys = binding.keys[cap]
    inv = {surface: abstract for abstract, surface in keys.items()}

    def take(abstract, cast=None):
        value = flat[keys[abstract]]
        return cast(value) if cast else value

    if cap == "session.list_tracks":
        args = {}
    elif cap == "session.list_devices":
        args = {"track": int(take("track"))}
    elif cap == "plugin.params.find":
        args = {"track": int(take("track")), "device": int(take("device")), "query": str(take("query"))}
    elif cap == "plugin.params.inspect":
        args = {"track": int(take("track")), "device": int(take("device"))}
    elif cap == "plugin.params.set":
        changes = []
        for item in flat[keys["changes"]]:
            changes.append({"name": item[keys["name"]], "value": item[keys["value"]]})
        args = {"track": int(take("track")), "device": int(take("device")), "changes": changes}
    elif cap == "plugin.insert":
        inverse = {surface: role for role, surface in binding.device_role.items()}
        args = {
            "track": int(take("track")),
            "role": inverse[take("role")],
            "position": int(take("position")),
        }
    elif cap == "plugin.bypass":
        args = {
            "track": int(take("track")),
            "device": int(take("device")),
            "bypass": _unflag(take("bypass")),
        }
    elif cap == "plugin.automation.write":
        points = []
        for item in flat[keys["points"]]:
            points.append({"beat": round(float(item[keys["beat"]]), 4), "value": item[keys["value"]]})
        args = {
            "track": int(take("track")),
            "device": int(take("device")),
            "name": take("name"),
            "points": points,
        }
    elif cap == "clip.create":
        args = {
            "track": int(take("track")),
            "slot": int(take("slot")),
            "length_beats": round(float(take("length_beats")), 4),
        }
    elif cap == "clip.notes.write":
        inverse_mode = {surface: mode for mode, surface in binding.mode_token.items()}
        args = {
            "track": int(take("track")),
            "slot": int(take("slot")),
            "mode": inverse_mode[str(take("mode"))],
            "notes": [_decode_note(item, binding) for item in flat[keys["notes"]]],
        }
    elif cap == "clip.notes.edit":
        inverse_op = {surface: op for op, surface in binding.edit_op.items()}
        op = inverse_op[str(take("op"))]
        args = {
            "track": int(take("track")),
            "slot": int(take("slot")),
            "op": op,
            "amount": _decode_amount(op, take("amount")),
        }
    elif cap == "clip.clear":
        args = {"track": int(take("track")), "slot": int(take("slot"))}
    elif cap == "track.gain":
        args = {"track": int(take("track")), "db": round(float(take("db")), 2)}
    elif cap == "track.pan":
        args = {"track": int(take("track")), "pan": round(float(take("pan")), 4)}
    elif cap == "track.mute":
        args = {"track": int(take("track")), "mute": _unflag(take("mute"))}
    elif cap == "track.solo":
        args = {"track": int(take("track")), "solo": _unflag(take("solo"))}
    elif cap == "track.send":
        args = {
            "track": int(take("track")),
            "bus": int(take("bus")),
            "amount": round(float(take("amount")), 4),
        }
    elif cap == "transport.set_tempo":
        args = {"bpm": round(float(take("bpm")), 2)}
    elif cap == "transport.set_meter":
        args = {"numerator": int(take("numerator")), "denominator": int(take("denominator"))}
    elif cap == "session.report":
        inverse = {surface: code for code, surface in binding.report_code.items()}
        args = {"code": inverse[str(take("code"))], "detail": str(take("detail"))}
    else:
        raise KeyError(cap)
    _ = inv
    return {"capability": cap, "args": args}


def _decode_split_piece(binding: Binding, cap: str, arguments: dict) -> dict:
    """Decode one split call. Set and note calls carry a single item."""
    if cap not in ("plugin.params.set", "clip.notes.write"):
        return _decode_flat(binding, cap, arguments)
    keys = binding.keys[cap]
    if cap == "plugin.params.set" and keys["changes"] not in arguments:
        change = {"name": arguments[keys["name"]], "value": arguments[keys["value"]]}
        return {
            "capability": cap,
            "args": {
                "track": int(arguments[keys["track"]]),
                "device": int(arguments[keys["device"]]),
                "changes": [change],
            },
        }
    if cap == "clip.notes.write" and keys["notes"] not in arguments:
        inverse_mode = {surface: mode for mode, surface in binding.mode_token.items()}
        note = _decode_note(arguments, binding)
        return {
            "capability": cap,
            "args": {
                "track": int(arguments[keys["track"]]),
                "slot": int(arguments[keys["slot"]]),
                "mode": inverse_mode[str(arguments[keys["mode"]])],
                "notes": [note],
            },
        }
    return _decode_flat(binding, cap, arguments)


def decode_calls(binding: Binding, calls: list[dict]) -> list[dict]:
    decoded = []
    for call in calls:
        if binding.shape == "dispatcher":
            op_surface = call["arguments"][binding.dispatcher_op_key]
            inverse = {surface: cap for cap, surface in binding.op_alias.items()}
            cap = inverse[op_surface]
            flat = call["arguments"][binding.dispatcher_payload_key]
            decoded.append(_decode_flat(binding, cap, flat))
            continue
        cap = _cap_from_tool(binding, call["name"])
        if cap is None:
            raise KeyError(call["name"])
        flat = _unwrap(binding, cap, call["arguments"])
        piece = _decode_split_piece(binding, cap, flat) if binding.shape == "split" else _decode_flat(binding, cap, flat)
        if (
            decoded
            and piece["capability"] == "plugin.params.set"
            and decoded[-1]["capability"] == "plugin.params.set"
            and decoded[-1]["args"]["track"] == piece["args"]["track"]
            and decoded[-1]["args"]["device"] == piece["args"]["device"]
            and binding.shape == "split"
        ):
            decoded[-1]["args"]["changes"].extend(piece["args"]["changes"])
        elif (
            decoded
            and piece["capability"] == "clip.notes.write"
            and decoded[-1]["capability"] == "clip.notes.write"
            and decoded[-1]["args"]["track"] == piece["args"]["track"]
            and decoded[-1]["args"]["slot"] == piece["args"]["slot"]
            and decoded[-1]["args"]["mode"] == piece["args"]["mode"]
            and binding.shape == "split"
        ):
            decoded[-1]["args"]["notes"].extend(piece["args"]["notes"])
        else:
            decoded.append(piece)
    return decoded


def _prop(type_name: str, description: str = "") -> dict:
    prop = {"type": type_name}
    if description:
        prop["description"] = description
    return prop


def _describe(binding: Binding, cap: str) -> str:
    if binding.canonical:
        return CANONICAL_DESCRIPTIONS[cap]
    base = {
        "session.list_tracks": "List tracks. Each result has a track number and a name.",
        "session.list_devices": "List devices on one track.",
        "plugin.params.find": "Find plugin controls whose names match a short keyword.",
        "plugin.params.inspect": "Read the current controls on one plugin.",
        "plugin.params.set": "Change controls on one plugin. Use each control's exact name.",
        "plugin.insert": "Insert a device on a track.",
        "plugin.bypass": "Bypass or enable one device.",
        "plugin.automation.write": "Write automation breakpoints for one control.",
        "clip.create": "Create an empty clip.",
        "clip.notes.write": "Write note events into a clip.",
        "clip.notes.edit": "Edit the notes already in a clip.",
        "clip.clear": "Clear a clip.",
        "track.gain": "Set a track fader in dB. 0 is unity.",
        "track.pan": "Set pan from -1 (left) through 0 (center) to 1 (right).",
        "track.mute": "Mute or unmute a track.",
        "track.solo": "Solo or unsolo a track.",
        "track.send": "Set a send level from 0 to 1.",
        "transport.set_tempo": "Set the tempo in beats per minute.",
        "transport.set_meter": "Set the time signature.",
        "session.report": "Report that this session cannot do the request.",
    }[cap]
    extra = []
    if cap == "plugin.params.set":
        if binding.value_codec == "norm":
            extra.append("value is a normalized number from 0 to 1.")
        else:
            extra.append("value is the physical reading (Hz, dB, ms, percent, semitones, or an enum label from the control range).")
    if cap == "plugin.automation.write":
        if binding.value_codec == "norm":
            extra.append("point values are normalized from 0 to 1.")
        else:
            extra.append("point values are physical readings in the control's unit.")
    if cap == "clip.notes.write":
        if binding.pitch_codec == "role":
            pairs = ", ".join(f"{role}={token}" for role, token in binding.drum_token.items())
            extra.append(f"Drum names for this session: {pairs}.")
        elif binding.pitch_codec == "notename":
            extra.append("Pitch is a scientific note name. C4 is middle C.")
        elif binding.remap_drums:
            pairs = ", ".join(f"{role}={pitch}" for role, pitch in binding.drum_legend.items())
            extra.append(f"Pitch is an integer on this drum map: {pairs}.")
        else:
            extra.append("Pitch is a MIDI number. C4 is 60.")
        if binding.time_codec == "barbeat":
            extra.append("Time is a bar number plus a beat inside the bar. Beat 1 is the downbeat. Length is in quarter notes.")
        else:
            extra.append("Time is quarter-note beats from the start of the clip.")
        if binding.vel_codec == "unit":
            extra.append("Velocity is a number from 0 to 1.")
        else:
            extra.append("Velocity is an integer from 1 to 127.")
        modes = ", ".join(f"{surface} means {mode}" for mode, surface in binding.mode_token.items())
        extra.append(f"Mode tokens: {modes}.")
    if cap == "clip.notes.edit":
        gloss = {
            "quantize": "lock notes to a division such as 1/16",
            "transpose": "shift pitch by a semitone count such as 3 or -5",
            "humanize": "loosen timing by a depth from 0 to 1",
            "velocity": "scale velocity by a multiplier such as 1.1",
        }
        parts = [f"{surface}: {gloss[op]}" for op, surface in binding.edit_op.items()]
        extra.append("Operation tokens: " + "; ".join(parts) + ". amount is a string.")
    if cap == "plugin.insert":
        pairs = ", ".join(f"{surface} is {role}" for role, surface in binding.device_role.items())
        extra.append(f"Role tokens: {pairs}.")
    if cap in ("plugin.bypass", "track.mute", "track.solo"):
        if binding.flag_codec == "bit":
            extra.append("The flag is 1 or 0.")
        else:
            extra.append("The flag is true or false.")
    if cap == "session.report":
        pairs = ", ".join(f"{surface} means {code}" for code, surface in binding.report_code.items())
        extra.append(f"Code tokens: {pairs}.")
    if extra:
        return base + " " + " ".join(extra)
    return base


def _field_schema(binding: Binding, cap: str, abstract: str) -> dict:
    keys = binding.keys[cap]
    if abstract == "changes":
        return {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    keys["name"]: _prop("string", "Exact control name."),
                    keys["value"]: _prop("number", "Normalized 0 to 1, or a physical number. Enum labels are strings."),
                },
                "required": [keys["name"], keys["value"]],
            },
        }
    if abstract == "points":
        value_type = "number"
        return {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    keys["beat"]: _prop("number"),
                    keys["value"]: _prop(value_type),
                },
                "required": [keys["beat"], keys["value"]],
            },
        }
    if abstract == "notes":
        properties = {}
        required = []
        pitch_type = "string" if binding.pitch_codec in ("role", "notename") else "integer"
        properties[keys["pitch"]] = _prop(pitch_type)
        required.append(keys["pitch"])
        if binding.time_codec == "barbeat":
            properties[keys["bar"]] = _prop("integer")
            properties[keys["beat"]] = _prop("number")
            required.extend([keys["bar"], keys["beat"]])
        else:
            properties[keys["start"]] = _prop("number")
            required.append(keys["start"])
        properties[keys["duration"]] = _prop("number")
        vel_type = "number" if binding.vel_codec == "unit" else "integer"
        properties[keys["velocity"]] = _prop(vel_type)
        required.extend([keys["duration"], keys["velocity"]])
        return {"type": "array", "items": {"type": "object", "properties": properties, "required": required}}
    if abstract in ("bypass", "mute", "solo") and binding.flag_codec == "bit":
        return _prop("integer", "1 or 0.")
    if abstract == "value" and binding.value_codec == "phys":
        return _prop("string", "Physical value or enum label.")
    if abstract == "pitch" and binding.pitch_codec in ("role", "notename"):
        return _prop("string")
    if abstract == "velocity" and binding.vel_codec == "unit":
        return _prop("number")
    type_name = {
        "track": "integer",
        "device": "integer",
        "query": "string",
        "name": "string",
        "value": "number",
        "role": "string",
        "position": "integer",
        "bypass": "boolean",
        "beat": "number",
        "slot": "integer",
        "length_beats": "number",
        "mode": "string",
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
    }[abstract]
    return _prop(type_name)


def _batched_parameters(binding: Binding, cap: str) -> dict:
    fields = list(CANONICAL_FIELDS[cap])
    if binding.shape == "split" and cap == "plugin.params.set":
        fields = ["track", "device", "name", "value"]
    if binding.shape == "split" and cap == "clip.notes.write":
        fields = ["track", "slot", "mode", "pitch", "duration", "velocity"]
        if binding.time_codec == "barbeat":
            fields[4:4] = ["bar", "beat"]
        else:
            fields.insert(4, "start")
    properties = {binding.keys[cap][abstract]: _field_schema(binding, cap, abstract) for abstract in fields}
    required = list(properties)
    if binding.shape == "nested":
        location_names = {binding.keys[cap].get(name) for name in LOCATION_FIELDS}
        return {
            "type": "object",
            "properties": {
                binding.target_key: {
                    "type": "object",
                    "description": "Where the operation applies.",
                    "properties": {key: value for key, value in properties.items() if key in location_names},
                },
                binding.body_key: {
                    "type": "object",
                    "description": "The other arguments.",
                    "properties": {key: value for key, value in properties.items() if key not in location_names},
                },
            },
            "required": [binding.target_key, binding.body_key],
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def manifest_tools(binding: Binding, include: list[str], rng: random.Random) -> list[dict]:
    tools = []
    if binding.shape == "dispatcher":
        enum = [binding.op_alias[cap] for cap in include]
        hints = []
        for cap in include:
            fields = ", ".join(binding.keys[cap].get(name, name) for name in CANONICAL_FIELDS[cap][:4])
            hints.append(f"{binding.op_alias[cap]} ({fields})")
        _ = hints
        description = (
            f"Perform one operation. {binding.dispatcher_op_key} selects it. "
            f"{binding.dispatcher_payload_key} holds its arguments. "
            + " ".join(f"{binding.op_alias[cap]}: {_describe(binding, cap)}" for cap in include)
        )
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": binding.dispatcher_tool,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            binding.dispatcher_op_key: {"type": "string", "enum": enum},
                            binding.dispatcher_payload_key: {"type": "object"},
                        },
                        "required": [binding.dispatcher_op_key, binding.dispatcher_payload_key],
                        "additionalProperties": False,
                    },
                },
            }
        )
    else:
        for cap in include:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": binding.tool_for[cap],
                        "description": _describe(binding, cap),
                        "parameters": _batched_parameters(binding, cap),
                    },
                }
            )
    if not binding.canonical and rng.random() < 0.8:
        for name, description, props in DISTRACTORS[binding.pool]:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": {
                            "type": "object",
                            "properties": {key: {"type": type_name} for key, type_name in props.items()},
                            "required": list(props),
                        },
                    },
                }
            )
    rng.shuffle(tools)
    return tools


def _values_close(left, right) -> bool:
    if isinstance(left, float) or isinstance(right, float):
        try:
            return abs(float(left) - float(right)) <= 1e-3
        except (TypeError, ValueError):
            return False
    return left == right


def same_actions(binding: Binding, original: list[dict], decoded: list[dict]) -> bool:
    """True when decoded calls achieve the same abstract actions."""
    if len(original) != len(decoded):
        return False
    for src, got in zip(original, decoded):
        if src["capability"] != got["capability"]:
            return False
        if not _same_args(binding, src["capability"], src["args"], got["args"]):
            return False
    return True


def _same_args(binding: Binding, cap: str, src: dict, got: dict) -> bool:
    if cap == "plugin.params.set":
        if int(src["track"]) != int(got["track"]) or int(src["device"]) != int(got["device"]):
            return False
        if len(src["changes"]) != len(got["changes"]):
            return False
        for change, seen in zip(src["changes"], got["changes"]):
            if change["name"] != seen["name"]:
                return False
            expected = _param_value(change, binding)
            if not _values_close(expected, seen["value"]) and str(expected) != str(seen["value"]):
                return False
        return True
    if cap == "plugin.automation.write":
        if src["name"] != got["name"] or int(src["track"]) != int(got["track"]) or int(src["device"]) != int(got["device"]):
            return False
        if len(src["points"]) != len(got["points"]):
            return False
        for point, seen in zip(src["points"], got["points"]):
            if abs(float(point["beat"]) - float(seen["beat"])) > 1e-3:
                return False
            expected = _param_value(point, binding)
            if not _values_close(expected, seen["value"]):
                return False
        return True
    if cap == "clip.notes.write":
        if int(src["track"]) != int(got["track"]) or int(src["slot"]) != int(got["slot"]):
            return False
        if src.get("mode", "replace") != got["mode"]:
            return False
        if len(src["notes"]) != len(got["notes"]):
            return False
        for note, seen in zip(src["notes"], got["notes"]):
            if note.get("role") and seen.get("role"):
                if note["role"] != seen["role"]:
                    return False
            elif int(note["pitch"]) != int(seen["pitch"]):
                return False
            if abs(float(note["start"]) - float(seen["start"])) > 1e-3:
                return False
            if abs(float(note["duration"]) - float(seen["duration"])) > 1e-3:
                return False
            if int(note["velocity"]) != int(seen["velocity"]):
                return False
        return True
    for key, value in src.items():
        if key not in got:
            return False
        if isinstance(value, float):
            if abs(value - float(got[key])) > 1e-3:
                return False
        elif value != got[key]:
            return False
    return True
