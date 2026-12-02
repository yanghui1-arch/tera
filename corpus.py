"""Adapt the existing paired CAIL2018 SFT archive to the facts-only protocol."""

from __future__ import annotations

import json
from dataclasses import dataclass

from egc.data import normalized_fact
from egc.io import index_unique
from egc.learned import MEMBER, VERSION
from egc.learned_audit import checked_zip
from egc.tera_data import target_char_spans, weak_roles


@dataclass(frozen=True)
class Case:
    identifier: str
    source_id: str
    facts: str
    answer: str
    target_mentions: tuple[tuple[int, int], ...]
    evidence: tuple[dict, ...]


def records(files, member):
    return [json.loads(line) for line in files[member].decode("utf-8").splitlines() if line.strip()]


def assistant_answer(row, reference, variant):
    for field in ("id", "dataset", "source_id", "split"):
        if row[field] != reference[field]:
            raise ValueError(f"Unpaired {variant} example: {reference['id']}")
    completion = row["completion"]
    if row["variant"] != variant or len(completion) != 1 or completion[0]["role"] != "assistant":
        raise ValueError(f"Invalid {variant} completion: {reference['id']}")
    return json.loads(completion[0]["content"])


def read_split(files, manifest, split):
    references = index_unique(records(files, f"{split}.references.jsonl"))
    direct = index_unique(records(files, f"direct.{split}.sft.jsonl"))
    bound = index_unique(records(files, f"bound.{split}.sft.jsonl")) if split == "train" else {}
    if len(references) != manifest["retained"][split] or not references or references.keys() != direct.keys():
        raise ValueError(f"Invalid reference/direct pairing for {split}")
    if split == "train" and references.keys() != bound.keys():
        raise ValueError("Invalid reference/bound pairing for train")

    cases = []
    for identifier, row in references.items():
        facts, months = row["facts"], row["sentence_months"]
        if (
            row["dataset"] != "cail_learned" or row["split"] != split
            or not isinstance(facts, str) or not facts.strip()
            or type(months) is not int or months <= 0
        ):
            raise ValueError(f"Invalid CAIL fixed-term source row: {identifier}")
        answer = assistant_answer(direct[identifier], row, "direct")
        if (
            set(answer) != {"reasoning", "sentence_months"}
            or not isinstance(answer["reasoning"], str) or not answer["reasoning"].strip()
            or type(answer["sentence_months"]) is not int or answer["sentence_months"] != months
        ):
            raise ValueError(f"Invalid rationale or changed CAIL month label: {identifier}")
        mentions, evidence = (), ()
        if split == "train":
            annotated = assistant_answer(bound[identifier], row, "bound")
            quotes = annotated.pop("evidence")
            if annotated != answer or not isinstance(quotes, list) or not quotes:
                raise ValueError(f"Inconsistent train supervision: {identifier}")
            mentions = tuple(tuple(span) for span in target_char_spans(facts, row["target_person"]))
            evidence = tuple(quotes)
        cases.append(Case(
            identifier, row["source_id"], facts,
            json.dumps(answer, ensure_ascii=False, separators=(",", ":")),
            mentions, evidence,
        ))
    return cases


def load_cail(archive):
    files = checked_zip(archive)
    manifest = json.loads(files["manifest.json"])
    if (
        manifest.get("version") != VERSION
        or manifest["source_pool_manifest"]["member"] != MEMBER
        or "training_correction" in manifest
    ):
        raise ValueError("Use the original screened CAIL experiment.zip archive")
    train, dev = (read_split(files, manifest, split) for split in ("train", "dev"))
    if (
        {c.identifier for c in train} & {c.identifier for c in dev}
        or {c.source_id for c in train} & {c.source_id for c in dev}
        or {normalized_fact(c.facts) for c in train} & {normalized_fact(c.facts) for c in dev}
    ):
        raise ValueError("CAIL train/dev overlap")
    return train, dev


def span_role_labels(case, spans):
    if not case.evidence:
        return [-100] * len(spans)
    labels, _ = weak_roles(case.facts, spans, list(case.evidence))
    return labels
