import json
from time import perf_counter

from helpdesk.assistant import validate_answer
from helpdesk.groundedness_judge import JUDGE_OPTIONS, judge_claim
from helpdesk.llm import MODEL, local_client, model_request


def baseline(claim, source_ids, evidence, sections):
    payload = {"claims": [{"text": claim, "source_ids": source_ids}]}
    try:
        validate_answer(payload, sections)
    except ValueError as error:
        return {"verdict": "unsupported", "explanation": str(error)}
    return {"verdict": "supported", "explanation": "The cited section IDs exist."}


def extractive(claim, source_ids, evidence, sections):
    quoted_ids = set()
    for item in evidence:
        section_id, quote = item["section_id"], item["quote"]
        if section_id not in sections or not quote.strip() or quote not in sections[section_id]:
            return {"verdict": "unsupported", "explanation": f"No exact quote match in {section_id}."}
        quoted_ids.add(section_id)
    if not quoted_ids or quoted_ids != set(source_ids):
        return {"verdict": "unsupported", "explanation": "Each cited section needs an exact quote."}
    return {"verdict": "supported", "explanation": "Every provided quote occurs in its cited section."}


def load_judge():
    client = local_client()
    model = next((item for item in client.list().models if item.model == MODEL), None)
    if model is None:
        raise RuntimeError(f"Run ollama pull {MODEL} first.")
    already_loaded = any(item.model == MODEL for item in client.ps().models)

    start = perf_counter()
    preload = client.generate(**model_request(), keep_alive="10m", options=JUDGE_OPTIONS)
    load_seconds = perf_counter() - start

    def judge(claim, source_ids, evidence, sections):
        return judge_claim(client, claim, sections, model=MODEL)

    return judge, {
        "model": MODEL,
        "request": model_request(),
        "digest": model.digest,
        "options": JUDGE_OPTIONS,
        "already_loaded": already_loaded,
        "model_load_seconds": load_seconds,
        "daemon_preload_seconds": (preload.load_duration / 1e9) if preload.load_duration is not None else None,
    }


def load_nli(model_dir):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    start = perf_counter()
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    labels = config["id2label"]
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model_dir / "model_quantized.onnx"), sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    load_seconds = perf_counter() - start
    input_names = {item.name for item in session.get_inputs()}

    def nli(claim, source_ids, evidence, sections):
        pair = tokenizer.encode("\n\n".join(sections.values()), claim)
        if len(pair.ids) > config["max_position_embeddings"]:
            raise ValueError("Evidence and claim exceed the model's token limit")
        token_fields = {
            "input_ids": pair.ids,
            "attention_mask": pair.attention_mask,
            "token_type_ids": pair.type_ids,
        }
        model_inputs = {}
        for name in input_names:
            model_inputs[name] = np.asarray([token_fields[name]], dtype=np.int64)
        logits = session.run(None, model_inputs)[0][0]

        # Shift the logits before exponentiating to keep softmax numerically stable.
        probabilities = np.exp(logits - max(logits))
        probabilities /= probabilities.sum()
        scores = {labels[str(index)]: float(score) for index, score in enumerate(probabilities)}
        if set(scores) != {"entailment", "contradiction", "neutral"} or not np.isfinite(probabilities).all():
            raise ValueError("Invalid NLI output")
        relation = max(scores, key=scores.get)
        return {
            "verdict": "supported" if relation == "entailment" else "unsupported",
            "relation": relation,
            "scores": scores,
        }

    return nli, {
        "model": "Xenova/nli-deberta-v3-xsmall (quantized ONNX)",
        "provider": "CPUExecutionProvider",
        "intra_op_threads": 2,
        "model_load_seconds": load_seconds,
    }
