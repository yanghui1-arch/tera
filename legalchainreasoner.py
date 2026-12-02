"""Inference implementation for the released LegalChainReasoner architecture."""

from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file

from .checkpoint import load_backbone
from .transformer_baselines import context_length, generate, local_tokenizer, native_stops

ENCODER_PREFIXES = ("node_attention.", "chain_transformation.", "crime_specific_transformations.",
                    "chain_gate.", "chain_fusion.")
EXPERT_PREFIX = "crime_specific_transformations."
DECODE = {"temperature": 0.6, "top_k": 5, "top_p": 0.1, "repetition_penalty": 1.176}


class ChainEncoder(nn.Module):
    def __init__(self, hidden_size, charges, heads=8):
        super().__init__()
        self.node_attention = nn.MultiheadAttention(hidden_size, heads, batch_first=True)
        # The layer positions match the author's saved state; dropout is inactive in eval mode.
        self.chain_transformation = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.LayerNorm(hidden_size),
            nn.ReLU(), nn.Dropout(), nn.Linear(hidden_size, hidden_size),
        )
        self.crime_specific_transformations = nn.ModuleDict({
            charge: nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.LayerNorm(hidden_size))
            for charge in charges
        })
        self.chain_gate = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.Sigmoid())
        self.chain_fusion = nn.Sequential(nn.Linear(2 * hidden_size, hidden_size), nn.LayerNorm(hidden_size))

    def forward(self, triples, charge):
        attended, _ = self.node_attention(triples, triples, triples, need_weights=False)
        residual = (triples + attended).mean(dim=1)
        common = self.chain_transformation(residual)
        expert = self.crime_specific_transformations[charge](common)
        return self.chain_fusion(torch.cat((residual, self.chain_gate(expert) * expert), dim=-1))


def load_states(checkpoint):
    if Path(checkpoint).suffix == ".safetensors":
        return load_file(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    return payload["model_state_dict"]


def trained_encoder(state, width, charges):
    available = {key[len(EXPERT_PREFIX):].split(".", 1)[0] for key in state if key.startswith(EXPERT_PREFIX)}
    if set(charges) - available:
        raise ValueError(f"No trained LCR experts for {sorted(set(charges) - available)}")
    encoder = ChainEncoder(width, sorted(available))
    encoder.load_state_dict({key: state[key] for key in state if key.startswith(ENCODER_PREFIXES)}, strict=True)
    return encoder


def load_lora(backbone, state, adapter):
    from peft import LoraConfig, PeftModel, get_peft_model

    weights = {key[len("llama."):]: val for key, val in state.items()
               if key.startswith("llama.") and (".lora_A." in key or ".lora_B." in key)}
    if adapter:
        if weights:
            raise ValueError("Use the checkpoint's LoRA or an external adapter, one at a time")
        return PeftModel.from_pretrained(backbone, str(adapter), is_trainable=False)
    if not weights:
        raise ValueError("The LCR checkpoint requires an embedded or separate trained LoRA")
    model = get_peft_model(backbone, LoraConfig(
        r=64, lora_alpha=128, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.2, bias="none",
    ))
    expected = {name for name, _ in model.named_parameters() if ".lora_A." in name or ".lora_B." in name}
    if expected != weights.keys():
        raise ValueError("LCR LoRA keys do not match the base model")
    model.load_state_dict(weights, strict=False)
    return model


class LegalChainReasoner:
    def __init__(self, base_path, checkpoint, adapter, chains, device, dtype):
        backbone = load_backbone(base_path, dtype)
        state = load_states(checkpoint)
        self.encoder = trained_encoder(state, backbone.config.hidden_size, chains.keys()).to(device, dtype).eval()
        self.tokenizer = local_tokenizer(base_path)
        self.stops = native_stops(backbone, self.tokenizer)
        self.context_length = context_length(backbone, self.tokenizer)
        self.model = load_lora(backbone, state, adapter).to(device).eval()
        self.chains = chains
        self.device = device
        self.encoded_by_charge = {}

    def lookup(self, charge):
        if charge not in self.encoded_by_charge:
            triples = self.chains[charge]
            components = list(dict.fromkeys(text for triple in triples for text in triple))
            vectors = {}
            embed = self.model.get_input_embeddings()
            for text in components:
                tokens = self.tokenizer(text, return_tensors="pt")["input_ids"].to(self.device)
                if not 0 < tokens.shape[-1] <= self.context_length:
                    raise ValueError(f"Unsupported LCR component length for {charge}")
                vectors[text] = embed(tokens)[0].mean(dim=0)
            tensor = torch.stack([torch.stack([vectors[text] for text in triple]) for triple in triples])
            self.encoded_by_charge[charge] = self.encoder(tensor, charge).unsqueeze(0)
        return self.encoded_by_charge[charge]

    @torch.inference_mode()
    def predict(self, case, limit):
        chains = self.lookup(case.charge)
        ids = self.tokenizer(case.facts.strip() + "判决理由：", return_tensors="pt")["input_ids"].to(self.device)
        length = chains.shape[1] + ids.shape[1]
        if length + limit > self.context_length:
            return "", "input_length"
        facts = self.model.get_input_embeddings()(ids)
        prompt = torch.cat((chains, facts), dim=1)
        mask = torch.ones((1, length), dtype=torch.long, device=self.device)
        return generate(self.model, self.tokenizer, {"inputs_embeds": prompt, "attention_mask": mask},
                        self.stops, limit, skip=0, sampling=DECODE)
