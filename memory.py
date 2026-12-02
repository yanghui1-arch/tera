"""Shared projection, implicit target encoding, and role-weighted span memory."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class EvidenceBank:
    keys: Tensor
    values_by_role: Tensor
    span_mask: Tensor
    role_logits: Tensor
    target_scores: Tensor


def mean_pool_spans(hidden, span_ids, span_width):
    """Pool contextual hidden states by span with one segmented reduction."""
    batch, _, hidden_size = hidden.shape
    valid = span_ids >= 0
    buckets = span_ids.clamp_min(0) + torch.arange(batch, device=hidden.device)[:, None] * span_width
    indices = buckets[valid]
    summed = hidden.new_zeros((batch * span_width, hidden_size), dtype=torch.float32)
    summed.index_add_(0, indices, hidden[valid].float())
    counts = torch.bincount(indices, minlength=batch * span_width).view(batch, span_width)
    means = summed.view(batch, span_width, hidden_size) / counts.clamp_min(1)[..., None]
    return means, counts > 0


class TargetEncoder(nn.Module):
    """Equations (3) and (4), with attention restricted to factual tokens."""

    def __init__(self, rank):
        super().__init__()
        self.features = nn.Linear(rank, rank)
        self.score = nn.Linear(rank, 1, bias=False)
        self.condition = nn.Linear(rank, rank, bias=False)

    def forward(self, fact_features, fact_mask):
        scores = self.score(torch.tanh(self.features(fact_features))).squeeze(-1).float()
        scores = scores.masked_fill(~fact_mask, -torch.inf)
        weights = scores.softmax(-1)
        target = (weights[..., None] * fact_features.float()).sum(dim=1)
        return self.condition(target), scores


class AttributionMemory(nn.Module):
    """Equations (2) and (5)–(8), followed by a gated residual before lm_head."""

    role_count = 3

    def __init__(self, hidden_size, rank):
        super().__init__()
        self.rank = rank
        self.norm = nn.LayerNorm(hidden_size)
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.target = TargetEncoder(rank)
        self.role_evidence = nn.Linear(rank, rank, bias=False)
        self.role_target = nn.Linear(rank, rank, bias=False)
        self.role_classifier = nn.Linear(rank, self.role_count)
        self.query = nn.Linear(rank, rank, bias=False)
        self.key = nn.Linear(rank, rank, bias=False)
        self.value = nn.Linear(rank, rank, bias=False)
        self.gate = nn.Linear(rank + self.role_count, 1)
        self.up = nn.Linear(self.role_count * rank, hidden_size, bias=False)
        nn.init.zeros_(self.up.weight)

    def project(self, hidden):
        return self.down(self.norm(hidden.to(self.norm.weight.dtype)))

    def build(self, hidden, fact_positions, span_ids, span_width):
        batch_index = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
        fact_states = hidden[batch_index, fact_positions.clamp_min(0)]
        target, scores = self.target(self.project(fact_states), fact_positions >= 0)
        span_states, span_mask = mean_pool_spans(fact_states, span_ids, span_width)
        evidence = self.project(span_states)
        role_hidden = self.role_evidence(evidence) + self.role_target(target)[:, None, :]
        logits = self.role_classifier(torch.tanh(role_hidden)).float()
        probabilities = logits.softmax(-1)
        values = self.value(evidence).float()
        # Append 1 to each value so Eq. (8) yields the channel mass in the same reduction.
        values_and_mass = F.pad(values, (0, 1), value=1.0)
        routed = probabilities[..., None] * values_and_mass.unsqueeze(-2)
        return EvidenceBank(self.key(evidence), routed, span_mask, logits, scores)

    def forward(self, prediction_states, bank):
        features = self.project(prediction_states)
        # A single span softmax preserves the role mass across all three channels.
        queries = self.query(features)
        relevance = torch.bmm(queries, bank.keys.transpose(1, 2)).float()
        relevance = (relevance * self.rank ** -0.5).masked_fill(~bank.span_mask[:, None, :], -torch.inf)
        content = relevance.softmax(-1)
        with torch.autocast(device_type=content.device.type, enabled=False):
            channels = torch.bmm(content, bank.values_by_role.flatten(-2))
        channels = channels.unflatten(-1, (self.role_count, self.rank + 1))
        summaries, masses = channels[..., :-1], channels[..., -1]
        gate = torch.sigmoid(self.gate(torch.cat((features.float(), masses), dim=-1)))
        delta = gate * self.up(summaries.flatten(-2))
        return prediction_states + delta.to(prediction_states.dtype)


def attribution_losses(bank, role_labels, target_mask):
    # Divide each auxiliary objective only by its labelled population.
    roles = F.cross_entropy(
        bank.role_logits.flatten(0, 1), role_labels.flatten(),
        ignore_index=-100, reduction="sum",
    ) / role_labels.ne(-100).sum().clamp_min(1)
    selected = target_mask.any(-1)
    scores = bank.target_scores[selected]
    mentions = target_mask[selected]
    normalizer = scores.logsumexp(-1)
    labelled_mass = scores.masked_fill(~mentions, -torch.inf).logsumexp(-1)
    target = (normalizer - labelled_mass).sum() / selected.sum().clamp_min(1)
    return roles, target
