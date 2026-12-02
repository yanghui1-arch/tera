"""Load a local text backbone and export both its weights and the TERA memory."""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from egc.io import digest, read_json, write_json
from egc.server import configure_chat, resolve_model, select_training_mode

from . import PROTOCOL
from .encoding import terminal_id
from .model import TeraCausalLM

LORA_PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj"]
MODEL_TYPES = {"llama", "qwen2", "qwen3"}


def load_backbone(model_path, dtype):
    config = read_json(Path(model_path) / "config.json")
    if config.get("model_type") not in MODEL_TYPES:
        raise ValueError("Supported text backbones are Llama, Qwen2 and Qwen3")
    return AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype, local_files_only=True,
        trust_remote_code=False, attn_implementation="sdpa",
    )


def load_tokenizer(path, model_config):
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
    if not tokenizer.is_fast:
        raise ValueError("TERA requires a fast tokenizer with character offsets")
    chat = configure_chat(tokenizer, model_config)
    eos_id = terminal_id(tokenizer, chat)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    return tokenizer, chat, eos_id, pad_id


def initialize(model_path, rank, role_weight, target_weight):
    backbone = load_backbone(model_path, "auto")
    parameters = backbone.num_parameters()
    mode = select_training_mode(parameters)
    if mode == "lora":
        from peft import LoraConfig, get_peft_model

        backbone = get_peft_model(backbone.to(torch.bfloat16), LoraConfig(
            r=64, lora_alpha=128, lora_dropout=0.05, bias="none",
            target_modules=LORA_PROJECTIONS, task_type="CAUSAL_LM",
        ))
    else:
        backbone = backbone.float()
    model = TeraCausalLM(backbone, rank, role_weight, target_weight)
    return model, parameters, mode


def save_artifact(model, tokenizer, output, identity):
    artifact = output / "artifact"
    artifact.mkdir(exist_ok=False)
    model.backbone.save_pretrained(artifact / "backbone", safe_serialization=True)
    tokenizer.save_pretrained(artifact / "tokenizer")
    memory = {name: value.detach().cpu().contiguous() for name, value in model.memory.state_dict().items()}
    save_file(memory, artifact / "memory.safetensors")
    write_json(artifact / "manifest.json", identity)
    return artifact


def load_artifact(artifact, device="cuda", base_path=None):
    artifact = Path(artifact)
    identity = read_json(artifact / "manifest.json")
    mode = identity["training_mode"]
    if identity["protocol"] != PROTOCOL or mode not in {"full", "lora"}:
        raise ValueError("Incompatible TERA artifact")
    model_path = artifact / "backbone" if mode == "full" else resolve_model(base_path or identity["model"])
    if mode == "lora" and digest(read_json(Path(model_path) / "config.json")) != identity["base_config_hash"]:
        raise ValueError("LoRA requires the original backbone configuration")
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    backbone = load_backbone(model_path, dtype)
    if backbone.num_parameters() != identity["backbone_parameters"]:
        raise ValueError("Artifact backbone parameter count does not match")
    if mode == "lora":
        from peft import PeftModel

        backbone = PeftModel.from_pretrained(backbone, artifact / "backbone", is_trainable=False)
    model = TeraCausalLM(backbone, identity["rank"], identity["role_weight"], identity["target_weight"])
    model.memory.load_state_dict(load_file(artifact / "memory.safetensors"), strict=True)
    tokenizer, chat, eos_id, _ = load_tokenizer(artifact / "tokenizer", model.config.to_dict())
    if chat["template_hash"] != identity["chat_protocol"]["template_hash"] or eos_id != identity["eos_token_id"]:
        raise ValueError("Artifact tokenizer does not match its training protocol")
    stop_ids = set(chat["stop_token_ids"]) | {eos_id}
    return model.to(device).eval(), tokenizer, stop_ids
