"""Run one CJOG or sentencing method on a fixed, ID-keyed case set."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path

from egc.io import digest, write_json
from egc.server import resolve_model

from .inference_data import cases_for, load_knowledge, normalize_generation

METHODS = ("tera", "direct", "statutory", "legalchainreasoner", "atts2s", "bart", "bert", "bert-ft", "electra")
REGRESSORS = {"bert", "bert-ft", "electra"}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cases", type=Path, help="JSONL with id, facts and optional given charge")
    source.add_argument("--archive", type=Path, help="Existing EGC experiment.zip")
    parser.add_argument("--split", choices=("dev", "test0", "test1", "test2"))
    parser.add_argument("--model", type=Path, help="Local backbone, task checkpoint, or TERA artifact")
    parser.add_argument("--base-model", type=Path, help="Optional relocated backbone for a LoRA TERA artifact")
    parser.add_argument("--adapter", type=Path, help="Trained local PEFT adapter")
    parser.add_argument("--checkpoint", type=Path, help="LegalChainReasoner weights")
    parser.add_argument("--knowledge", type=Path, help="Charge-indexed statutes/triplets JSON")
    parser.add_argument("--output", type=Path, required=True, help="New prediction directory")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    if options.model is None:
        parser.error("--model is required")
    if (options.archive is None) != (options.split is None):
        parser.error("--split is required exactly when --archive is specified")
    if (options.knowledge is not None) != (options.method in {"statutory", "legalchainreasoner"}):
        parser.error("--knowledge is required for statutory and legalchainreasoner")
    if (options.checkpoint is not None) != (options.method == "legalchainreasoner"):
        parser.error("--checkpoint is required only for legalchainreasoner")
    if options.adapter and options.method not in {"direct", "statutory", "legalchainreasoner"}:
        parser.error("--adapter is only supported by direct, statutory and legalchainreasoner")
    if options.base_model and options.method != "tera":
        parser.error("--base-model is only supported by tera")
    if options.max_new_tokens is None:
        options.max_new_tokens = 400 if options.method == "legalchainreasoner" else 512
    if options.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    return options


def predictor(options, cases, device, dtype):
    method, model_path, limit = options.method, options.model, options.max_new_tokens
    if method == "tera":
        from .checkpoint import load_artifact
        from .model import generate_opinion
        model, tok, stops = load_artifact(model_path, device=device, base_path=options.base_model)

        def predict(case):
            text, finish = generate_opinion(model, tok, case.facts, stops, max_new_tokens=limit,
                                           fail_on_overlength=False)
            return normalize_generation(text, finish)

        return predict
    if method == "atts2s":
        from .att_s2s import AttS2S
        decoder = AttS2S(model_path, device)
        return lambda case: normalize_generation(*decoder.generate(case.facts, limit), narrative=True)

    from .transformer_baselines import BartBaseline, CausalBaseline, SentenceRegressor
    model_path = resolve_model(model_path)
    if method in REGRESSORS:
        regressor = SentenceRegressor(model_path, method, device, dtype)

        def predict(case):
            months, finish = regressor.predict(case)
            return {"text": None, "reasoning": None, "sentence_months": months, "finish_reason": finish}

        return predict
    if method == "bart":
        decoder = BartBaseline(model_path, device, dtype)
        return lambda case: normalize_generation(*decoder.predict(case, limit), narrative=True)
    if method == "legalchainreasoner":
        from .legalchainreasoner import LegalChainReasoner
        chains = load_knowledge(options.knowledge, cases, method)
        decoder = LegalChainReasoner(model_path, options.checkpoint, options.adapter, chains, device, dtype)
        return lambda case: normalize_generation(*decoder.predict(case, limit), narrative=True)

    statutes = load_knowledge(options.knowledge, cases, method) if method == "statutory" else {}
    decoder = CausalBaseline(model_path, options.adapter, device, dtype)
    return lambda case: normalize_generation(*decoder.predict(case, limit, statutes.get(case.charge)))


def write_predictions(output, manifest, cases, predict):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", manifest)
    finish_counts = Counter()
    numeric = reasoning = joint = 0
    with (output / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for case in cases:
            result = predict(case)
            finish_counts[result["finish_reason"]] += 1
            valid_months = result["sentence_months"] is not None
            valid_reasoning = result["reasoning"] is not None
            numeric += valid_months
            reasoning += valid_reasoning
            joint += valid_months and valid_reasoning
            stream.write(json.dumps({"id": case.id, **result}, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(output / "coverage.json", {
        "cases": len(cases), "valid_sentence_months": numeric, "valid_reasoning": reasoning,
        "valid_joint": joint, "finish_reasons": dict(finish_counts),
    })


def run(options):
    import torch

    if options.output.exists():
        raise FileExistsError(options.output)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one server GPU through CUDA_VISIBLE_DEVICES")
    device = "cuda"
    dtype = torch.bfloat16 if options.method not in {"tera", "atts2s"} and torch.cuda.is_bf16_supported() else torch.float32
    if options.method == "tera" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("TERA serving requires a BF16-capable server GPU")
    recorded_dtype = torch.bfloat16 if options.method == "tera" else dtype
    torch.manual_seed(options.seed)
    cases = cases_for(options)
    uses_charge = options.method in {"statutory", "legalchainreasoner"}
    manifest = {
        "method": options.method, "model": str(options.model.resolve()), "seed": options.seed,
        "split": options.split, "source": str((options.archive or options.cases).resolve()),
        "input_policy": "facts_and_given_charge" if uses_charge else "facts_only",
        "facts_hash": digest([[case.id, case.facts] for case in cases]),
        "given_charge_hash": digest([[case.id, case.charge] for case in cases]) if uses_charge else None,
        "max_new_tokens": None if options.method in REGRESSORS else options.max_new_tokens,
        "device": device, "backbone_dtype": str(recorded_dtype),
    }
    for field in ("knowledge", "checkpoint", "adapter", "base_model"):
        path = getattr(options, field)
        if path:
            manifest[field] = str(path.resolve())
    predict = predictor(options, cases, device, dtype)
    write_predictions(options.output, manifest, cases, predict)


if __name__ == "__main__":
    run(arguments())
