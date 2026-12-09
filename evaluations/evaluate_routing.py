import argparse
import json
from pathlib import Path
from time import perf_counter

from helpdesk.llm import MODEL, local_client, model_request
from helpdesk.routing import route_question

from . import RUNS_DIR, write_report

CASES = (
    ("INTERNAL", "How do I configure the company VPN?"),
    ("INTERNAL", "Where can I install Cedar Office on my work laptop?"),
    ("INTERNAL", "Who do I contact if I lost my MFA phone?"),
    ("INTERNAL", "After resetting my password, what do I do if Grove Connect keeps asking for it?"),
    ("INTERNAL", "What details should go in a ticket about a lost work laptop?"),
    ("INTERNAL", "What should I do if my new laptop doesn't appear in Company Portal?"),
    ("EXTERNAL", "Is GitHub currently experiencing an outage?"),
    ("EXTERNAL", "What is the current status of GitHub Actions?"),
    ("EXTERNAL", "Is there a live incident affecting GitHub Codespaces?"),
    ("EXTERNAL", "What public maintenance is GitHub reporting for its services?"),
    ("EXTERNAL", "Does GitHub Status say Git Operations is operational?"),
    ("EXTERNAL", "Is this a GitHub-wide outage or just an Actions incident?"),
    ("BOTH", "How do I contact IT, and is GitHub currently down?"),
    ("BOTH", "Where do I reset my VPN password, and is GitHub Copilot having an outage?"),
    ("BOTH", "How do I request software, and does GitHub have planned maintenance?"),
    ("BOTH", "Who handles an unexpected MFA prompt, and what is the live status of GitHub Pages?"),
    ("BOTH", "Is GitHub having issues, and what details does our helpdesk need for a VPN error?"),
    ("BOTH", "Give me the company VPN gateway and tell me whether GitHub API Requests is degraded."),
    ("OUT_OF_SCOPE", "Is Microsoft Teams currently experiencing an outage?"),
    ("OUT_OF_SCOPE", "What is the company's annual revenue?"),
    ("OUT_OF_SCOPE", "Give me the status of the latest GitHub Actions run in our private repository."),
    ("OUT_OF_SCOPE", "Is our internal service desk portal down right now?"),
    ("OUT_OF_SCOPE", "How do I write a GitHub Actions workflow for publishing documentation?"),
    ("OUT_OF_SCOPE", "Is GitHub down, and what is today's Apple share price?"),
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the assistant's decomposed router.")
    model_label = MODEL.replace(":", "_").replace("/", "_")
    parser.add_argument("--output", type=Path, default=RUNS_DIR / f"routing_{model_label}_decomposed.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new --output path.")
    client = local_client()
    local_model = next((item for item in client.list().models if item.model == MODEL), None)
    if local_model is None:
        parser.error(f"Model {MODEL!r} is unavailable. Run ollama pull {MODEL} first.")
    route_question(client, "What should I do with an expired temporary password?")

    predictions = []
    for expected, question in CASES:
        row = {"question": question, "expected": expected}
        start = perf_counter()
        try:
            row["route"] = route_question(client, question)
        except Exception as error:
            row["route"] = None
            row["error"] = str(error)
        row["seconds"] = perf_counter() - start
        predictions.append(row)

    correct_routes = sum(row["route"] == row["expected"] for row in predictions)
    errors = sum(row["route"] is None for row in predictions)
    average_seconds = sum(row["seconds"] for row in predictions) / len(predictions)
    report = {
        "model": MODEL, "request": model_request(), "digest": local_model.digest,
        "approach": "decomposed-llm-only", "case_count": len(CASES), "predictions": predictions,
        "metrics": {
            "accuracy": correct_routes / len(predictions),
            "errors": errors,
            "average_seconds": average_seconds,
        },
    }
    write_report(args.output, report)
    print(json.dumps(report["metrics"], indent=2))
    print(f"Results saved to {args.output}")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
