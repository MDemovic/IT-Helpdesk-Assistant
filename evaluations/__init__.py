import json
from pathlib import Path

EVALUATION_DIR = Path(__file__).resolve().parent
RUNS_DIR = EVALUATION_DIR / "runs"


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
