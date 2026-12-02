"""Server entry point for CAIL2018 facts-only supervised fine-tuning."""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from math import isfinite
from pathlib import Path

from egc.io import digest, read_json, write_json
from egc.server import resolve_model

from . import PROTOCOL
from .corpus import load_cail
from .encoding import collate, encode_case

DEFAULT_ARCHIVE = Path("data/learned_v2_screened/experiment.zip")
DEFAULT_MODEL = "/mnt/yanghui/models/Qwen/Qwen3-4B"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--role-weight", type=float, default=0.1)
    parser.add_argument("--target-weight", type=float, default=0.1)
    args = parser.parse_args()
    if min(args.epochs, args.max_length, args.batch_size, args.gradient_accumulation, args.rank) < 1:
        parser.error("Epochs, max length, batch size, gradient accumulation and rank must be positive")
    if (
        not all(isfinite(x) for x in (args.learning_rate, args.role_weight, args.target_weight))
        or args.learning_rate <= 0 or min(args.role_weight, args.target_weight) < 0
    ):
        parser.error("Learning rate must be positive and auxiliary weights must be nonnegative and finite")
    return args


def train(args):
    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    from .checkpoint import initialize, load_tokenizer, save_artifact

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose one BF16-capable server GPU through CUDA_VISIBLE_DEVICES")
    model_path = resolve_model(args.model)
    archive = args.archive.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    trainer = None
    stage = "input"
    try:
        set_seed(args.seed)
        config = read_json(Path(model_path) / "config.json")
        if args.max_length > config["max_position_embeddings"]:
            raise ValueError("Configured length exceeds model context")
        tokenizer, chat, eos_id, pad_id = load_tokenizer(model_path, config)
        train_cases, dev_cases = load_cail(archive)
        train_rows = [encode_case(tokenizer, c, eos_id, args.max_length, supervised=True) for c in train_cases]
        dev_rows = [encode_case(tokenizer, c, eos_id, args.max_length, supervised=False) for c in dev_cases]
        stage = "model"
        model, parameters, mode = initialize(model_path, args.rank, args.role_weight, args.target_weight)
        identity = {
            "protocol": PROTOCOL, "dataset": "CAIL2018", "archive": str(archive),
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "model": model_path, "base_config_hash": digest(config), "training_mode": mode,
            "backbone_parameters": parameters,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "train_cases": len(train_rows), "dev_cases": len(dev_rows),
            "rank": args.rank, "role_weight": args.role_weight, "target_weight": args.target_weight,
            "seed": args.seed, "epochs": args.epochs, "learning_rate": args.learning_rate,
            "batch_size": args.batch_size, "gradient_accumulation": args.gradient_accumulation,
            "max_length": args.max_length, "eos_token_id": eos_id, "chat_protocol": chat,
            "maximum_tokens_by_split": {
                "train": max(len(row["input_ids"]) for row in train_rows),
                "dev": max(len(row["input_ids"]) for row in dev_rows),
            },
            "train_cases_with_role_labels": sum(any(v != -100 for v in row["role_labels"]) for row in train_rows),
            "train_cases_with_target_mentions": sum(any(row["target_mask"]) for row in train_rows),
        }
        write_json(output / "run_manifest.json", identity)
        training = TrainingArguments(
            output_dir=str(output / "trainer"),
            seed=args.seed, data_seed=args.seed,
            num_train_epochs=args.epochs, learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            eval_strategy="epoch", save_strategy="no", logging_steps=10, disable_tqdm=True,
            prediction_loss_only=True, label_names=["labels"], remove_unused_columns=False, report_to=[],
        )
        trainer = Trainer(
            model=model, args=training, train_dataset=train_rows, eval_dataset=dev_rows,
            data_collator=partial(collate, pad_id=pad_id),
        )
        stage = "train"
        result = trainer.train()
        trainer.state.save_to_json(str(output / "trainer_state.json"))
        write_json(output / "train_metrics.json", result.metrics)
        stage = "export"
        artifact = save_artifact(model, tokenizer, output, identity)
        write_json(output / "status.json", {"status": "complete", "steps": result.global_step, "artifact": str(artifact)})
    except Exception as exc:
        write_json(output / "status.json", {"status": "failed", "stage": stage, "error_type": type(exc).__name__})
        if trainer is not None and not (output / "trainer_state.json").exists():
            trainer.state.save_to_json(str(output / "trainer_state.json"))
        raise


if __name__ == "__main__":
    train(arguments())
