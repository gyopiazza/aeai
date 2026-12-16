# MCP contract

Two layers stay separate.

**Capabilities** (`schemas/capabilities.json`) are the jobs: set a plugin control, write notes into a clip, move a fader, set the tempo. Argument names in that file are the internal names used to build data. The model is not shown those ids.

**A session binding** is one host's tools. Names, key names, nesting, value units, and drum maps are chosen per example. The system line never lists tools. The tool list for that turn does, in the MiniCPM tool block (or, for a non-MiniCPM checkpoint, as JSON in the system message).

About 8% of non-drum training rows use the reference binding in `schemas/mcp/canonical.tools.json`. The rest use other names. Holdout uses a third set that shares no tool name and no argument key with training. Plugin control names (`Cutoff`, `Band3_Gain`, and the rest) are device data. Those strings do repeat, because the model has to copy the name the plugin reported.

## What a call looks like

The same house-drum command is trained as many surfaces. One holdout surface is:

- tool `commit_score`
- keys `deck`, `pattern`, `policy`, `tones`
- drum tokens `kick=bd`, `closed_hat=chh`, `clap=cp`
- velocity from 0 to 1
- mode `overwrite` for replace

A training surface for the same command might be `set_notes` with `lane`, `clip`, `note_list`, MIDI pitch numbers, and velocity from 1 to 127. The description on that turn says which one it is.

Note events are the music abstraction. The model does not write a Standard MIDI File. Pitch is a MIDI number (C4 = 60), a note name, or a drum token from the tool description. Time is beats from the start of the clip, or a bar plus a beat. Drum numbers follow the map in the description, which is General MIDI on some sessions and a different rack on others.

Plugin values are either normalized 0–1 or a physical reading (Hz, dB, ms, percent, an enum label). The tool description says which. Curves for the synthetic devices live in `src/aeai/dsp.py`.

If the device has no such control, the model calls `session.report` when that function is in the list, and otherwise answers with one short sentence.

## Reference tools

`schemas/mcp/canonical.tools.json` is a JSON-RPC `tools/list` result a DAW host can implement. It is one valid binding, not the one the model memorizes. Shapes covered in training, under varying names:

| Shape | Call layout |
| --- | --- |
| `batched` | One function, lists for notes and parameter changes |
| `split` | One function call per note or per parameter change |
| `nested` | Location fields in one object, the rest in another |
| `dispatcher` | A single function whose operation token selects the job |

## Running it against a live MCP server

`src/aeai/runtime/adapter.py` does not rename tools.

1. Call `tools/list` on the DAW server.
2. `build_turn(user_text, mcp_tools)` makes the messages and the OpenAI-style tool list.
3. Generate with the base model plus `runs/default/adapter`, `enable_thinking=False` for MiniCPM.
4. `parse_model_output(text)` returns `tools/call` requests.
5. The host executes those requests. The names in them are the host's names.

Pass the live tool list on every turn. A server that renames `plugin_params_set` to something else still matches, as long as the description says what the function does and what its keys mean.
