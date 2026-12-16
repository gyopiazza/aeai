"""LoRA fine-tune. The base model is a config value, capped at 2B parameters.

Default: openbmb/MiniCPM5-1B, No-Think, tool calls only.
This script does not start a run unless you execute it.
"""

from __future__ import annotations

import argparse
import inspect
import json
import tomllib
from pathlib import Path

from aeai.model_gate import assert_small_enough
from aeai.prompt import JSON_REPLY
from aeai.wire import render_output

ROOT = Path(__file__).resolve().parents[2]


def default_config() -> dict:
    return {
        "model_name": "openbmb/MiniCPM5-1B",
        "max_parameters": 2_000_000_000,
        "tool_format": "auto",
        "quantization": "auto",
        "precision": "auto",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "learning_rate": 2e-4,
        "num_train_epochs": 2,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_length": 2048,
        "warmup_ratio": 0.03,
        "logging_steps": 10,
        "save_steps": 200,
        "eval_steps": 200,
        "output_dir": "runs/default",
        "train_file": "data/processed/train.jsonl",
        "val_file": "data/processed/val.jsonl",
        "seed": 17,
        "report_to": "none",
    }


def load_config(path: Path | None) -> dict:
    config = default_config()
    if path and path.exists():
        with path.open("rb") as handle:
            config.update(tomllib.load(handle))
    return config


def resolve_format(model_name: str, tool_format: str) -> str:
    if tool_format == "auto":
        if "minicpm" in model_name.lower():
            return "minicpm5_xml"
        return "json_calls"
    if tool_format not in ("minicpm5_xml", "json_calls"):
        raise SystemExit("tool_format must be auto, minicpm5_xml, or json_calls")
    return tool_format


def row_to_messages(row: dict, tool_format: str) -> tuple[list[dict], str]:
    messages = []
    for turn in row["history"]:
        if turn["role"] == "assistant":
            content = render_output(turn.get("calls") or [], turn.get("text") or "", tool_format)
            messages.append({"role": "assistant", "content": content})
        else:
            messages.append({"role": turn["role"], "content": turn["content"]})
    completion = render_output(row["output"].get("calls") or [], row["output"].get("text") or "", tool_format)
    return messages, completion


def render_prompt(tokenizer, messages: list[dict], tools: list[dict], tool_format: str) -> str:
    if tool_format == "minicpm5_xml":
        try:
            return tokenizer.apply_chat_template(
                messages,
                tools=tools,
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=False,
            )
        except TypeError:
            pass
    copied = []
    for index, message in enumerate(messages):
        content = message["content"]
        if index == 0 and message["role"] == "system":
            content = content + "\n\nFunctions:\n" + json.dumps(tools, ensure_ascii=False) + "\n\n" + JSON_REPLY
        copied.append({"role": message["role"], "content": content})
    return tokenizer.apply_chat_template(copied, add_generation_prompt=True, tokenize=False)


def build_records(rows: list[dict], tokenizer, tool_format: str, max_length: int) -> tuple[list[dict], int]:
    records = []
    skipped = 0
    end = "<|im_end|>\n" if tool_format == "minicpm5_xml" else (tokenizer.eos_token or "")
    for row in rows:
        messages, completion = row_to_messages(row, tool_format)
        if not completion.strip():
            skipped += 1
            continue
        prompt = render_prompt(tokenizer, messages, row["tools"], tool_format)
        if end and not completion.endswith(end):
            completion = completion + end
        length = len(tokenizer(prompt + completion, add_special_tokens=False)["input_ids"])
        if length > max_length:
            skipped += 1
            continue
        records.append({"prompt": prompt, "completion": completion})
    return records, skipped


def _supported(cls, values: dict) -> dict:
    params = inspect.signature(cls.__init__).parameters
    return {key: value for key, value in values.items() if key in params}


def _quantization(requested: str, torch) -> str:
    if requested == "none":
        return "none"
    cuda = torch.cuda.is_available()
    if requested == "4bit":
        if not cuda:
            raise SystemExit("quantization=4bit needs a CUDA GPU. Use quantization=none on CPU.")
        return "4bit"
    if not cuda:
        return "none"
    try:
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / (1024**3)
    except Exception:
        vram = 16
    if vram <= 24:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            print("bitsandbytes is not installed. Training in 16-bit LoRA.")
            return "none"
        return "4bit"
    return "none"


def _precision(requested: str, quantization: str, torch) -> str:
    if quantization == "4bit":
        if torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
            return "bf16"
        return "fp16"
    if requested != "auto":
        return requested
    if torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
        return "bf16"
    if torch.cuda.is_available():
        return "fp16"
    return "fp32"


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA-tune a small DAW tool-use model.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "train.toml")
    parser.add_argument("--dry-run", action="store_true", help="Check the config and data. Do not load weights.")
    args = parser.parse_args()
    config = load_config(args.config if args.config.exists() else None)
    tool_format = resolve_format(config["model_name"], config["tool_format"])
    train_path = ROOT / config["train_file"]
    val_path = ROOT / config["val_file"]
    if not train_path.exists():
        raise SystemExit(f"Missing {train_path}. Run: python -m aeai.data.prepare")
    train_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    val_rows = []
    if val_path.exists():
        val_rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(
        json.dumps(
            {
                "model_name": config["model_name"],
                "tool_format": tool_format,
                "train_rows": len(train_rows),
                "val_rows": len(val_rows),
                "max_parameters": config["max_parameters"],
            },
            indent=2,
        )
    )
    if args.dry_run:
        print("Dry run only. Weights were not loaded.")
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer

    hf_config = AutoConfig.from_pretrained(config["model_name"])
    estimate = assert_small_enough(hf_config.to_dict(), int(config["max_parameters"]))
    print(f"Parameter estimate {estimate / 1e9:.3f}B")

    set_seed(int(config["seed"]))
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization = _quantization(config["quantization"], torch)
    precision = _precision(config["precision"], quantization, torch)
    print(f"quantization={quantization} precision={precision}")

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    model_kwargs = {"torch_dtype": dtype, "attn_implementation": "sdpa"}
    if quantization == "4bit":
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"
    elif torch.cuda.is_available():
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(config["model_name"], **model_kwargs)
    counted = sum(param.numel() for param in model.parameters())
    if quantization != "4bit" and counted > int(config["max_parameters"]):
        raise SystemExit(f"Loaded model has {counted} parameters, above {config['max_parameters']}.")
    model.config.use_cache = False

    train_records, skipped_train = build_records(train_rows, tokenizer, tool_format, int(config["max_length"]))
    val_records, skipped_val = build_records(val_rows, tokenizer, tool_format, int(config["max_length"]))
    print(f"trainable rows {len(train_records)} skipped {skipped_train}; val {len(val_records)} skipped {skipped_val}")
    if not train_records:
        raise SystemExit("No rows fit max_length.")

    if quantization == "4bit":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    module_names = {name.split(".")[-1] for name, _ in model.named_modules()}
    targets = [
        name
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        if name in module_names
    ]
    if not targets:
        raise SystemExit(f"No LoRA target modules in this architecture. Saw: {sorted(module_names)[:30]}")
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(config["lora_r"]),
            lora_alpha=int(config["lora_alpha"]),
            lora_dropout=float(config["lora_dropout"]),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
        ),
    )
    model.print_trainable_parameters()

    output_dir = ROOT / config["output_dir"]
    sft_values = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(config["num_train_epochs"]),
        "per_device_train_batch_size": int(config["per_device_train_batch_size"]),
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": int(config["gradient_accumulation_steps"]),
        "learning_rate": float(config["learning_rate"]),
        "warmup_ratio": float(config["warmup_ratio"]),
        "lr_scheduler_type": "cosine",
        "bf16": precision == "bf16",
        "fp16": precision == "fp16",
        "max_length": int(config["max_length"]),
        "packing": False,
        "completion_only_loss": True,
        "logging_steps": int(config["logging_steps"]),
        "save_steps": int(config["save_steps"]),
        "eval_strategy": "steps" if val_records else "no",
        "eval_steps": int(config["eval_steps"]),
        "save_total_limit": 2,
        "report_to": config["report_to"] if config["report_to"] != "none" else [],
        "seed": int(config["seed"]),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "remove_unused_columns": False,
        "dataset_kwargs": {"skip_prepare_dataset": True},
    }
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**_supported(SFTConfig, sft_values)),
        train_dataset=Dataset.from_list(train_records),
        eval_dataset=Dataset.from_list(val_records) if val_records else None,
        processing_class=tokenizer,
    )
    trainer.train()
    adapter_dir = output_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    (output_dir / "train_meta.json").write_text(
        json.dumps(
            {
                "model_name": config["model_name"],
                "tool_format": tool_format,
                "estimate_parameters": estimate,
                "quantization": quantization,
                "precision": precision,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved adapter to {adapter_dir}")


if __name__ == "__main__":
    main()
