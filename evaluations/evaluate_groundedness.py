import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

from helpdesk import DATA_DIR
from helpdesk.assistant import section_context
from helpdesk.llm import MODEL

from . import EVALUATION_DIR, RUNS_DIR, write_report
from .groundedness_validators import baseline, extractive, load_judge, load_nli

DEFAULT_DATASET = EVALUATION_DIR / "groundedness_cases.json"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def corpus_sections(snapshots):
    chunks = json.loads((DATA_DIR / "knowledge_base_chunks.json").read_text(encoding="utf-8"))
    chunk_ids = []
    documents = []
    metadata_rows = []
    for chunk in chunks:
        chunk_ids.append(chunk["id"])
        documents.append(chunk["content"])
        metadata = chunk["source"].copy()
        metadata["sections"] = json.dumps(metadata["sections"])
        metadata_rows.append(metadata)

    # Match the shape of one Chroma query so the same citation checks apply.
    matches = {
        "ids": [chunk_ids],
        "documents": [documents],
        "metadatas": [metadata_rows],
    }
    context, sources = section_context(matches)
    verified_sections = {(sources[section["id"]], section["content"]) for section in context}
    texts = {}
    for section_id, snapshot in snapshots.items():
        location = "{path} | {heading} | lines {start_line}-{end_line}".format(**snapshot)
        if (location, snapshot["text"]) not in verified_sections:
            raise ValueError(f"Dataset snapshot does not match the knowledge base for {section_id}")
        texts[section_id] = snapshot["text"]
    return texts


def metrics(rows):
    true_acceptances = 0
    true_rejections = 0
    false_acceptances = 0
    false_rejections = 0
    scored_cases = 0
    durations = []
    for row in rows:
        if row["seconds"] is not None:
            durations.append(row["seconds"])
        if row["status"] != "ok":
            continue

        scored_cases += 1
        expected = row["expected"]
        verdict = row["verdict"]
        if expected == verdict == "supported":
            true_acceptances += 1
        elif expected == verdict == "unsupported":
            true_rejections += 1
        elif expected == "unsupported" and verdict == "supported":
            false_acceptances += 1
        elif expected == "supported" and verdict == "unsupported":
            false_rejections += 1

    accepted_claims = true_acceptances + false_acceptances
    supported_claims = true_acceptances + false_rejections
    total_seconds = sum(durations)
    f1_denominator = accepted_claims + supported_claims
    return {
        "accuracy": (true_acceptances + true_rejections) / scored_cases if scored_cases else None,
        "precision": true_acceptances / accepted_claims if accepted_claims else None,
        "recall": true_acceptances / supported_claims if supported_claims else None,
        "f1": 2 * true_acceptances / f1_denominator if f1_denominator else None,
        "true_acceptances": true_acceptances,
        "true_rejections": true_rejections,
        "false_acceptances": false_acceptances,
        "false_rejections": false_rejections,
        "scored_cases": scored_cases,
        "error_cases": len(rows) - scored_cases,
        "case_total_seconds": total_seconds,
        "case_average_seconds": total_seconds / len(durations) if durations else None,
    }


def evaluate(cases, sections, initialize):
    wall_start = perf_counter()
    runtime = {}
    load_error = None
    try:
        validate, runtime = initialize()
    except Exception as error:
        load_error = f"{type(error).__name__}: {error}"
    setup_seconds = perf_counter() - wall_start

    rows = []
    for case in cases:
        cited_ids = case["source_ids"]
        cited = {section_id: sections[section_id] for section_id in cited_ids if section_id in sections}
        # Expected labels and rationales are report fields, not validator inputs.
        row = {key: case[key] for key in ("id", "category", "claim", "expected", "rationale", "source_ids")}
        if load_error:
            row.update(status="error", verdict=None, error=load_error, seconds=None)
            rows.append(row)
            continue

        start = perf_counter()
        try:
            result = validate(case["claim"], cited_ids, case["evidence"], cited)
            if result["verdict"] not in {"supported", "unsupported"}:
                raise ValueError("Invalid verdict")
            row.update(result, status="ok")
        except Exception as error:
            row.update(status="error", verdict=None, error=f"{type(error).__name__}: {error}")
        row["seconds"] = perf_counter() - start
        rows.append(row)

    return {
        "runtime": runtime,
        "setup_seconds": setup_seconds,
        "elapsed_seconds": perf_counter() - wall_start,
        "load_error": load_error,
        "metrics": metrics(rows),
        "predictions": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare four local groundedness validators.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model-dir", type=Path, default=DATA_DIR / "groundedness_model")
    model_label = MODEL.replace(":", "_").replace("/", "_")
    parser.add_argument("--output", type=Path, default=RUNS_DIR / f"groundedness_{model_label}.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new --output path.")

    data = json.loads(args.dataset.read_text(encoding="utf-8-sig"))
    sections = corpus_sections(data["sections"])
    cases = data["cases"]
    if any(case["expected"] not in {"supported", "unsupported"} for case in cases):
        parser.error("Dataset contains an unknown expected verdict")
    package_versions = {}
    for package in ("chromadb", "ollama", "onnxruntime", "numpy", "tokenizers"):
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = None

    methods = {
        "baseline": lambda: (baseline, {"model_load_seconds": 0.0}),
        "extractive": lambda: (extractive, {"model_load_seconds": 0.0}),
        "nli": lambda: load_nli(args.model_dir),
        "llm_judge": load_judge,
    }
    report = {
        "dataset_version": data["version"],
        "dataset_sha256": file_hash(args.dataset),
        "review_status": data["review_status"],
        "case_count": len(cases),
        "environment": {
            "platform": platform.platform(),
            "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "packages": package_versions,
        },
        "nli_file_sha256": {
            name: file_hash(args.model_dir / name)
            for name in ("config.json", "tokenizer.json", "model_quantized.onnx")
            if (args.model_dir / name).is_file()
        },
        "methods": {},
    }
    for name, initialize in methods.items():
        print(f"Running {name} on {len(cases)} cases...", flush=True)
        result = evaluate(cases, sections, initialize)
        report["methods"][name] = result
        print(json.dumps(result["metrics"]), flush=True)
    write_report(args.output, report)
    print(f"Results saved to {args.output}")
    return int(any(result["metrics"]["error_cases"] for result in report["methods"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
