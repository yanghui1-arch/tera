"""Local Transformer generators and trained sentence regression heads."""

import math

import torch
from transformers import (
    AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer, GenerationConfig,
)

from egc.server import configure_chat, render_chat

from .checkpoint import load_backbone
from .encoding import terminal_id
from .inference_data import cjog_messages


def local_tokenizer(path):
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def load_task_model(factory, path, dtype):
    model, diagnostics = factory.from_pretrained(
        path, dtype=dtype, local_files_only=True, trust_remote_code=False, output_loading_info=True,
    )
    for kind in ("missing_keys", "mismatched_keys", "error_msgs"):
        if diagnostics.get(kind):
            raise ValueError(f"Task checkpoint did not load completely: {kind}={diagnostics[kind]}")
    return model


def ids_tuple(value):
    if value is None:
        return ()
    return (value,) if isinstance(value, int) else tuple(value)


def native_stops(model, tokenizer):
    stops = set(ids_tuple(model.generation_config.eos_token_id)) | set(ids_tuple(tokenizer.eos_token_id))
    if not stops:
        raise ValueError("The checkpoint requires EOS token IDs")
    return stops


def context_length(model, tokenizer):
    return min(getattr(model.config, "max_position_embeddings", None) or tokenizer.model_max_length,
               tokenizer.model_max_length)


def generate(model, tokenizer, tokenizer_input, stops, max_new_tokens, skip, sampling=None):
    config = model.generation_config
    pad_id = tokenizer.pad_token_id
    generation = GenerationConfig(
        max_new_tokens=max_new_tokens, do_sample=sampling is not None, use_cache=True,
        bos_token_id=config.bos_token_id, decoder_start_token_id=config.decoder_start_token_id,
        forced_bos_token_id=config.forced_bos_token_id,
        eos_token_id=sorted(stops), pad_token_id=pad_id if pad_id is not None else min(stops),
        **(sampling or {}),
    )
    output = model.generate(**tokenizer_input, generation_config=generation)
    new = output[0, skip:].tolist()
    finish = "stop" if new and new[-1] in stops else "length"
    return tokenizer.decode(new, skip_special_tokens=True), finish


class CausalBaseline:
    def __init__(self, path, adapter, device, dtype):
        model = load_backbone(path, dtype)
        tokenizer = local_tokenizer(path)
        if tokenizer.chat_template or model.config.model_type == "qwen2":
            chat = configure_chat(tokenizer, model.config.to_dict())
            self.stops = native_stops(model, tokenizer) | set(chat["stop_token_ids"]) | {terminal_id(tokenizer, chat)}
        else:
            self.stops = native_stops(model, tokenizer)
        self.tokenizer = tokenizer
        self.context_length = context_length(model, self.tokenizer)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        self.model = model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def predict(self, case, limit, statute=None):
        messages = cjog_messages(case.facts, statute, case.charge)
        chat = bool(self.tokenizer.chat_template)
        if chat:
            prompt = render_chat(self.tokenizer, messages)
        else:
            prompt = "\n\n".join((messages[0]["content"], messages[1]["content"], "裁判意见："))
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=not chat).to(self.device)
        prefix = inputs["input_ids"].shape[-1]
        if prefix + limit > self.context_length:
            return "", "input_length"
        return generate(self.model, self.tokenizer, inputs, self.stops, limit, skip=prefix)


class BartBaseline:
    def __init__(self, path, device, dtype):
        self.tokenizer = local_tokenizer(path)
        self.model = load_task_model(AutoModelForSeq2SeqLM, path, dtype)
        if self.model.config.model_type not in {"bart", "mbart"}:
            raise ValueError("BART requires a BART-family CJOG checkpoint")
        self.stops = native_stops(self.model, self.tokenizer)
        self.context_length = context_length(self.model, self.tokenizer)
        self.model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def predict(self, case, limit):
        if limit + 1 > self.context_length:
            raise ValueError("Generation budget exceeds the BART decoder context")
        inputs = self.tokenizer(case.facts.strip(), return_tensors="pt").to(self.device)
        if inputs["input_ids"].shape[-1] > self.context_length:
            return "", "input_length"
        return generate(self.model, self.tokenizer, inputs, self.stops, limit, skip=1)


class SentenceRegressor:
    def __init__(self, path, method, device, dtype):
        self.tokenizer = local_tokenizer(path)
        self.model = load_task_model(AutoModelForSequenceClassification, path, dtype)
        expected = "electra" if method == "electra" else "bert"
        if self.model.config.model_type != expected or self.model.config.num_labels != 1:
            raise ValueError(f"{method} requires a trained single-output {expected} checkpoint")
        self.context_length = context_length(self.model, self.tokenizer)
        self.model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def predict(self, case):
        inputs = self.tokenizer(case.facts.strip(), return_tensors="pt").to(self.device)
        if inputs["input_ids"].shape[-1] > self.context_length:
            return None, "input_length"
        months = self.model(**inputs).logits.float().item()
        if not math.isfinite(months) or months < 0:
            return None, "invalid_regression"
        return months, "stop"
