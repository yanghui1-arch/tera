"""Align prompt tokens to facts, sentence spans, and separate training labels."""

from __future__ import annotations

from dataclasses import dataclass

from egc.server import render_chat
from egc.tera_data import sentence_spans

from .corpus import Case, span_role_labels

IGNORE = -100
SYSTEM = (
    '根据案情事实生成刑事裁判意见，仅输出一个 JSON 对象。'
    'reasoning 为裁判理由，sentence_months 为非负整数月数。'
)
FACT_PREFIX = "案情事实：\n"


@dataclass(frozen=True)
class FactLayout:
    input_ids: list[int]
    fact_positions: list[int]
    fact_offsets: list[tuple[int, int]]
    span_ids: list[int]
    spans: list[tuple[int, int]]


def span_assignment(offsets, spans):
    """Assign each crossing token to the span with largest character overlap."""
    assignments, cursor = [], 0
    for lo, hi in offsets:
        while cursor < len(spans) and spans[cursor][1] <= lo:
            cursor += 1
        best_span, best_overlap = -1, 0
        index = cursor
        while index < len(spans) and spans[index][0] < hi:
            start, end = spans[index]
            overlap = min(hi, end) - max(lo, start)
            if overlap > best_overlap:
                best_span, best_overlap = index, overlap
            index += 1
        assignments.append(best_span)
    active = sorted(set(assignments) - {-1})
    remap = {original: compact for compact, original in enumerate(active)}
    return [remap.get(i, -1) for i in assignments], [spans[i] for i in active]


def fact_layout(tokenizer, facts):
    if not facts.strip():
        raise ValueError("A nonempty factual description is required")
    # Chat templates may trim a whole message. Keep the original character domain explicit.
    stripped = facts.strip()
    left_trim = len(facts) - len(facts.lstrip())
    content = FACT_PREFIX + stripped
    prompt = render_chat(tokenizer, [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": content},
    ])
    if prompt.count(content) != 1:
        raise ValueError("Chat template must preserve one unambiguous fact section")
    start = prompt.index(content) + len(FACT_PREFIX)
    end = start + len(stripped)
    encoding = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoding["input_ids"], encoding["offset_mapping"]
    if len(ids) != len(offsets):
        raise ValueError("Tokenizer returned mismatched IDs and offsets")
    fact_positions, fact_offsets = [], []
    special_ids = set(tokenizer.all_special_ids)
    for i, (lo, hi) in enumerate(offsets):
        if lo < hi and lo < end and start < hi:
            if ids[i] in special_ids:
                raise ValueError("A chat control token occurred inside the facts")
            fact_positions.append(i)
            fact_offsets.append((max(lo, start) - start + left_trim, min(hi, end) - start + left_trim))
    span_ids, spans = span_assignment(fact_offsets, sentence_spans(facts))
    if not fact_positions or not spans:
        raise ValueError("Facts did not produce any usable memory tokens or spans")
    return FactLayout(ids, fact_positions, fact_offsets, span_ids, spans)


def terminal_id(tokenizer, chat_protocol):
    terminal = chat_protocol["completion_end_token"]
    if terminal is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("The tokenizer must define an EOS token")
        return tokenizer.eos_token_id
    ids = tokenizer.encode(terminal, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError("Expected a single native termination token")
    return ids[0]


def encode_case(tokenizer, case: Case, eos_id, max_length, supervised):
    layout = fact_layout(tokenizer, case.facts)
    completion = tokenizer.encode(case.answer, add_special_tokens=False)
    if not completion or set(completion) & set(tokenizer.all_special_ids):
        raise ValueError(f"Invalid answer tokens: {case.identifier}")
    input_ids = layout.input_ids + completion + [eos_id]
    if len(input_ids) > max_length:
        raise ValueError(f"Overlength example {case.identifier}: {len(input_ids)} > {max_length}")
    role_labels = span_role_labels(case, layout.spans) if supervised else [IGNORE] * len(layout.spans)
    mentions = case.target_mentions if supervised else ()
    return {
        "input_ids": input_ids,
        "labels": [IGNORE] * len(layout.input_ids) + completion + [eos_id],
        "fact_positions": layout.fact_positions,
        "span_ids": layout.span_ids,
        "span_count": len(layout.spans),
        "role_labels": role_labels,
        "target_mask": [any(lo < b and a < hi for a, b in mentions) for lo, hi in layout.fact_offsets],
    }


def collate(rows, pad_id):
    """Right-pad sequence, fact-token, and span axes independently."""
    import torch

    token_width = max(len(row["input_ids"]) for row in rows)
    fact_width = max(len(row["fact_positions"]) for row in rows)
    span_width = max(row["span_count"] for row in rows)

    def padded(key, width, value, dtype=torch.long):
        return torch.tensor(
            [row[key] + [value] * (width - len(row[key])) for row in rows], dtype=dtype,
        )

    return {
        "input_ids": padded("input_ids", token_width, pad_id),
        "attention_mask": torch.arange(token_width)[None, :] < torch.tensor(
            [len(row["input_ids"]) for row in rows]
        )[:, None],
        "labels": padded("labels", token_width, IGNORE),
        "fact_positions": padded("fact_positions", fact_width, -1),
        "span_ids": padded("span_ids", fact_width, -1),
        "role_labels": padded("role_labels", span_width, IGNORE),
        "target_mask": padded("target_mask", fact_width, False, torch.bool),
    }
