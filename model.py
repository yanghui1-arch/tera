"""Join the facts-only bank to a causal LM at supervised generation positions."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .encoding import IGNORE, fact_layout
from .memory import AttributionMemory, EvidenceBank, attribution_losses


@dataclass(frozen=True)
class DecodeState:
    past_key_values: object
    bank: EvidenceBank


class TeraCausalLM(nn.Module):
    def __init__(self, backbone, rank, role_weight, target_weight):
        super().__init__()
        self.backbone = backbone
        self.config = self.base.config
        self.memory = AttributionMemory(self.config.hidden_size, rank)
        self.role_weight = role_weight
        self.target_weight = target_weight

    @property
    def base(self):
        get_base_model = getattr(self.backbone, "get_base_model", None)
        return get_base_model() if get_base_model else self.backbone

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs,
        )

    def forward(self, input_ids, attention_mask, labels, fact_positions, span_ids, role_labels, target_mask):
        hidden = self.base.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True,
        ).last_hidden_state
        shifted_labels = labels[:, 1:]
        predict = shifted_labels != IGNORE
        # Pack only autoregressive answer positions, then run the large LM head only on valid states.
        query_width = int(predict.sum(dim=1).max().item())
        batch_indices, prediction_indices = predict.nonzero(as_tuple=True)
        packed_positions = predict.long().cumsum(1)[batch_indices, prediction_indices] - 1
        query = hidden.new_zeros((hidden.shape[0], query_width, hidden.shape[-1]))
        query[batch_indices, packed_positions] = hidden[batch_indices, prediction_indices]
        bank = self.memory.build(hidden, fact_positions, span_ids, span_width=role_labels.shape[1])
        adjusted = self.memory(query, bank)[batch_indices, packed_positions]
        logits = self.base.lm_head(adjusted)
        loss = F.cross_entropy(logits.float(), shifted_labels[batch_indices, prediction_indices])
        if self.training:
            roles, target = attribution_losses(bank, role_labels, target_mask)
            loss = loss + self.role_weight * roles + self.target_weight * target
        return {"loss": loss}

    def prefill(self, input_ids, fact_positions, span_ids, span_width):
        output = self.base.model(input_ids=input_ids, use_cache=True, return_dict=True)
        bank = self.memory.build(output.last_hidden_state, fact_positions, span_ids, span_width)
        last_hidden = self.memory(output.last_hidden_state[:, -1:], bank)
        return self.base.lm_head(last_hidden)[:, -1], DecodeState(output.past_key_values, bank)

    def decode_step(self, token, state):
        output = self.base.model(
            input_ids=token, past_key_values=state.past_key_values, use_cache=True, return_dict=True,
        )
        last_hidden = self.memory(output.last_hidden_state[:, -1:], state.bank)
        return self.base.lm_head(last_hidden)[:, -1], DecodeState(output.past_key_values, state.bank)


@torch.inference_mode()
def generate_opinion(model, tokenizer, facts, stop_ids, max_new_tokens=512, *, fail_on_overlength=True):
    """Decode one independent fact-only case with a request-local memory bank."""
    if model.training or max_new_tokens < 1 or not stop_ids:
        raise ValueError("Generation requires eval mode, a positive budget, and stop IDs")
    layout = fact_layout(tokenizer, facts)
    if len(layout.input_ids) + max_new_tokens > model.config.max_position_embeddings:
        if fail_on_overlength:
            raise ValueError("Prompt plus generation budget exceeds the backbone context")
        return "", "input_length"

    def on_device(values):
        return torch.tensor([values], device=next(model.parameters()).device)

    parameter = next(model.base.model.parameters())
    with torch.autocast(device_type=parameter.device.type, dtype=parameter.dtype,
                        enabled=parameter.dtype in {torch.float16, torch.bfloat16}):
        logits, state = model.prefill(
            on_device(layout.input_ids), on_device(layout.fact_positions),
            on_device(layout.span_ids), len(layout.spans),
        )
        tokens = []
        finish = "length"
        for position in range(max_new_tokens):
            token = logits.argmax(-1, keepdim=True)
            token_id = token.item()
            if token_id in stop_ids:
                finish = "stop"
                break
            tokens.append(token_id)
            if position + 1 < max_new_tokens:
                logits, state = model.decode_step(token, state)
    return tokenizer.decode(tokens, skip_special_tokens=True), finish
