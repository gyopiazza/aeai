# aeai

Trains a small model to drive plugins and write music by calling whatever MCP tools the current session exposes. The default checkpoint is [MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B). Anything over 2B parameters is refused.

The model does not emit MIDI files or engineering essays. It emits tool calls. Names, argument keys, nesting, and units change on every example, so it has to read the schema it was given. A reference schema lives in `schemas/mcp/canonical.tools.json`. Most of the training data uses other names on purpose. See `docs/MCP.md`.

The splits in `data/processed/` are ready to train. `python -m aeai.eval_holdout` checks that the holdout vocabulary does not appear in training and that every call decodes back to the action it came from.

## Train in Google Colab

1. Open [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb).
2. Set the runtime to a GPU (T4 is enough).
3. Run the cells from top to bottom.

The notebook clones this repo, installs the training libraries, and runs `python -m aeai.train`. The adapter is written to `runs/default/adapter`. The base weights are not modified.

If the GPU runs out of memory, set these in `configs/train.toml` and run the train cell again:

```toml
quantization = "4bit"
max_length = 1536
```

## Train with Docker

Docker is the local path. You do not install Python packages on the host.

Prepare is already done in this repo. Run it again after you add DAW episodes, or if you change `configs/prepare.toml`:

```bash
docker compose build
docker compose run --rm prepare
```

Check the splits:

```bash
docker compose run --rm train python -m aeai.eval_holdout
```

Start training.

On a Mac, or any machine without an NVIDIA GPU, this uses the CPU image. A 1B LoRA will run, and it will be slow. For a real run, use Colab or a Linux machine with a GPU:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml build train
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm train
```

The GPU file needs an NVIDIA driver and [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). The adapter is written to `./runs/default/adapter` on the host.

A dry run prints the row counts and does not download weights:

```bash
docker compose run --rm train python -m aeai.train --dry-run
```

## Add DAW episodes

`data/raw/daw/daw_mcp_train.jsonl` is one training source. From the repo root, regenerate it offline. Values are computed from the device curves and rejected if they do not match the command:

```bash
python data/raw/daw/generate_dataset.py
```

`--teacher` reads one JSON object (`concept` and `phys`) from stdin and refuses a normalized float. The default run does not call a model.

Rebuild the splits so the new lines are included:

```bash
PYTHONPATH=src python -m aeai.data.prepare
```

That rewrites `data/processed/train.jsonl`, `val.jsonl`, and `holdout.jsonl`. Training reads those files, not the raw JSONL. Inside Docker, `docker compose run --rm prepare` is the same rebuild.

## Change the model

Edit `configs/train.toml`:

```toml
model_name = "openbmb/MiniCPM5-1B"
max_parameters = 2000000000
tool_format = "auto"
```

`tool_format = "auto"` uses MiniCPM XML calls for a MiniCPM checkpoint, and one JSON object `{"calls":[...]}` for any other checkpoint. Set `minicpm5_xml` or `json_calls` to force one. Training stops if the config looks larger than `max_parameters`.

## Files

| Path | What it is |
| --- | --- |
| `data/processed/` | Train, val, and holdout rows |
| `data/raw/daw/` | Generated DAW episodes, one training source |
| `schemas/capabilities.json` | The stable actions |
| `schemas/mcp/canonical.tools.json` | One reference MCP `tools/list` |
| `docs/DATASETS.md` | Which datasets are in, and which were left out |
| `docs/MCP.md` | How a live session is bound |
| `configs/train.toml` | Model, LoRA, lengths |
| `configs/prepare.toml` | How many episodes to build |
