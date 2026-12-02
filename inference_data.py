"""Case and knowledge inputs, plus output normalization for CJOG comparisons."""

from dataclasses import dataclass
import re
from pathlib import Path

from egc.evaluate import parse_output
from egc.io import index_unique, read_json, read_rows
from egc.learned_audit import checked_zip

from .corpus import records
from .encoding import FACT_PREFIX, SYSTEM


@dataclass(frozen=True)
class InferenceCase:
    id: str
    facts: str
    charge: str | None


def cases_for(arguments):
    if arguments.archive:
        files = checked_zip(arguments.archive)
        rows = records(files, f"{arguments.split}.references.jsonl")
    else:
        rows = read_rows(arguments.cases)
    if not rows:
        raise ValueError("The input must contain at least one case")
    index_unique(rows)
    cases = []
    for row in rows:
        identifier, facts = row["id"], row.get("facts", row.get("justice"))
        charge = row.get("charge", row.get("caseCause"))
        if not isinstance(identifier, str) or not identifier.strip() or not isinstance(facts, str) or not facts.strip():
            raise ValueError("A case requires an id and nonempty facts")
        if charge is not None and (not isinstance(charge, str) or not charge.strip()):
            raise ValueError(f"Invalid charge for case {identifier}")
        cases.append(InferenceCase(identifier, facts, charge.strip() if charge else None))
    return cases


def chain_triplets(path):
    triplets = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = tuple(part.strip() for part in line.split(" -> "))
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"Expected a premise -> situation -> conclusion at {path}:{number}")
        triplets.append(parts)
    if not triplets:
        raise ValueError(f"No triplets at {path}")
    return triplets


def load_knowledge(index, cases, variant):
    entries = read_json(index)
    required = sorted({case.charge or "" for case in cases})
    if "" in required:
        raise ValueError(f"{variant} requires a given charge for each case")
    missing = set(required) - set(entries)
    if missing:
        raise ValueError(f"Missing {variant} resources for {sorted(missing)}")
    result = {}
    for charge in required:
        resource = entries[charge]
        if variant == "legalchainreasoner":
            result[charge] = chain_triplets(Path(index).parent / resource["chain_file"])
        else:
            statutes = resource["statutes"]
            if not isinstance(statutes, str) or not statutes.strip():
                raise ValueError(f"Missing statutory text for {charge}")
            result[charge] = statutes.strip()
    return result


def cjog_messages(facts, statute=None, charge=None):
    content = FACT_PREFIX + facts.strip()
    if statute is not None:
        content += f"\n给定罪名：{charge}\n供参考的法条：\n{statute}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


PRISON_TERM = re.compile(
    r"(?:判决如下\s*[:：]\s*)?判处\s*有期徒刑\s*([0-9]+)\s*个?月\s*[。.]?\s*$"
)


def normalize_generation(text, finish, narrative=False):
    result = {"text": text, "finish_reason": finish, "reasoning": None, "sentence_months": None}
    if finish != "stop":
        return result
    answer = parse_output(text)
    if answer is not None:
        result.update(reasoning=answer["reasoning"], sentence_months=answer["sentence_months"])
    elif narrative:
        match = PRISON_TERM.search(text)
        if match:
            reasoning = text[:match.start()].strip()
            try:
                months = int(match[1])
            except ValueError:
                return result
            result.update(reasoning=reasoning or None, sentence_months=months)
    return result
