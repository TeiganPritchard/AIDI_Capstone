"""Frozen six-feature predictor, local TreeSHAP, and Ollama explanations."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import xgboost as xgb


PROJECT = Path(__file__).resolve().parent
LLM_MODEL = os.environ.get("DEMO_LLM_MODEL", "qwen2.5:1.5b")
OLLAMA_URL = "http://127.0.0.1:11434"

# Score scales are input constraints; observed training ranges are not limits.
INPUT_SCALES = {
    "recovery_score": {"minimum": 0, "maximum": 100},
    "sleep_quality": {"minimum": 0, "maximum": 10},
    "fatigue_index": {"minimum": 0, "maximum": None},
    "training_load": {"minimum": 0, "maximum": None},
    "stress_level": {"minimum": 0, "maximum": 1},
    "hydration_level": {"minimum": 0, "maximum": 100},
}

# General training guidance, independent of any claim that changing an input
# causes a change in real-world injury risk. Low/high comparisons below use
# study medians, not clinical thresholds.
TRAINING_TIPS = {
    "recovery_score": ("lower", "Make room to recover", "Consider giving yourself more recovery time before your next hard session. An easier session is one option to discuss with your coach."),
    "fatigue_index": ("higher", "Ease up when you're tired", "If you feel fatigued, consider a lighter session and allow time to recover rather than pushing through."),
    "training_load": ("higher", "Review your training load", "Review your recent workload with your coach and build up gradually instead of making sudden increases."),
    "sleep_quality": ("lower", "Protect your sleep", "Make consistent sleep and recovery a priority before your next demanding session."),
    "stress_level": ("higher", "Leave room for recovery", "Consider how training fits alongside other stresses and discuss a manageable workload with your coach."),
    "hydration_level": ("lower", "Keep hydration in the plan", "Plan regular opportunities to hydrate around training, especially in hot conditions."),
}


def training_guidance(result):
    fields = {f["name"]: f for f in model_assets()[1]["fields"]}
    suggestions = []
    for factor in result["factors"]:
        relative, title, text = TRAINING_TIPS[factor["feature"]]
        median = fields[factor["feature"]]["median"]
        matches = factor["value"] < median if relative == "lower" else factor["value"] > median
        if factor["direction"] == "increases" and matches:
            suggestions.append({"feature": factor["feature"], "title": title, "text": text})
    return suggestions[:2] or [{
        "feature": None, "title": "Keep recovery in your routine",
        "text": "Keep regular recovery time in your training plan. Use how you feel and your coach's advice alongside this check-in.",
    }]


def ollama_request(path, payload=None, timeout=5):
    request = Request(
        OLLAMA_URL + path,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def llm_status():
    try:
        models = ollama_request("/api/tags").get("models", [])
        ready = any(m["name"] == LLM_MODEL for m in models)
        return {"ready": ready, "model": LLM_MODEL}
    except (OSError, ValueError):
        return {"ready": False, "model": LLM_MODEL}


@lru_cache(maxsize=1)
def model_assets():
    directory = PROJECT / "demo_model"
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if hashlib.sha256((directory / "model.ubj").read_bytes()).hexdigest() != metadata["model_sha256"]:
        raise ValueError("The demo model file does not match its metadata.")
    booster = xgb.Booster(params={"nthread": 4})
    booster.load_model(directory / "model.ubj")
    return booster, metadata


def schema():
    _, metadata = model_assets()
    fields = [field | {
        "observed_minimum": field["minimum"], "observed_maximum": field["maximum"],
    } | INPUT_SCALES[field["name"]] for field in metadata["fields"]]
    return metadata | {"fields": fields, "llm": llm_status()}


def predict(values):
    booster, metadata = model_assets()
    fields = metadata["fields"]
    names = [f["name"] for f in fields]
    if not isinstance(values, dict) or set(values) != set(names):
        raise ValueError("Enter all six feature values.")
    for field in fields:
        value = values[field["name"]]
        if type(value) not in (int, float) or abs(value) > float(np.finfo(np.float32).max) or not np.isfinite(value):
            raise ValueError(f"{field['name']} must be a finite number within the supported numeric range.")
        scale = INPUT_SCALES[field["name"]]
        if value < scale["minimum"]:
            raise ValueError(f"{field['name']} cannot be below {scale['minimum']:g}.")
        if scale["maximum"] is not None and value > scale["maximum"]:
            raise ValueError(f"{field['name']} cannot be above {scale['maximum']:g}.")
    matrix = xgb.DMatrix(np.array([[values[n] for n in names]], dtype=np.float32))
    margin = float(booster.predict(matrix, output_margin=True)[0])
    temperature = metadata["temperature"]
    probability = float(1 / (1 + np.exp(-margin / temperature)))
    cutoff = metadata["cutoffs"][0]
    contributions = booster.predict(matrix, pred_contribs=True)[0]
    factors = sorted([
        {"feature": name, "value": values[name], "shap": float(contributions[i]),
         "direction": "increases" if contributions[i] > 0 else "decreases" if contributions[i] < 0 else "neutral"}
        for i, name in enumerate(names)
    ], key=lambda f: abs(f["shap"]), reverse=True)
    return {
        "run_id": metadata["source_run"], "prediction": "High Risk" if probability >= cutoff else "Low Risk",
        "probability": probability, "cutoff": cutoff, "factors": factors,
        "base_value": float(contributions[-1]), "raw_margin": margin,
        "outside_study_range": [f["name"] for f in fields
                                if not f["minimum"] <= values[f["name"]] <= f["maximum"]],
    }


def explain(values):
    result = predict(values)
    suggestions = training_guidance(result)
    fields = {f["name"]: f for f in model_assets()[1]["fields"]}
    main = result["factors"][0]
    median = fields[main["feature"]]["median"]
    relative = "lower" if main["value"] < median else "higher" if main["value"] > median else "typical"
    effect = "pushing this estimate up" if main["direction"] == "increases" else "helping keep this estimate lower"
    facts = [
        f"Your {relative} {main['feature'].replace('_', ' ')} ({main['value']:g}) "
        f"is the biggest factor {effect}."
    ]
    action_features = {s["feature"] for s in suggestions}
    secondary = next((f for f in result["factors"][1:3] if f["feature"] in action_features), None)
    if secondary:
        facts.append(f"Your {secondary['feature'].replace('_', ' ')} ({secondary['value']:g}) also adds to this estimate.")
    facts.append(suggestions[0]["text"])
    try:
        response = ollama_request("/api/chat", {
            "model": LLM_MODEL, "stream": False,
            "messages": [
                {"role": "system", "content": (
                    "You write athlete-facing messages for Aura. Rephrase the draft into 2 or 3 short, "
                    "natural sentences using 'you' and 'your'. Start with the biggest factor raising or lowering "
                    "this estimate. Name the measured feature exactly as written: a recovery score is not recovery time. "
                    "Preserve its direction and include the supplied practical suggestion using 'consider'. "
                    "Do not infer consistent habits or training history from one score. "
                    "Add no new facts, advice, reassurance, greetings, headings, lists, or promises. "
                    "Describe an estimate, not a cause of injury. Do not give medical treatments, specific rest "
                    "durations, or permission to train. Do not suggest reducing hydration, sleep or recovery."
                )},
                {"role": "user", "content": " ".join(facts)},
            ],
            "options": {"temperature": 0, "seed": 42, "num_predict": 240, "num_ctx": 2048},
            "keep_alive": "30m",
        }, timeout=120)
        text = response.get("message", {}).get("content", "").strip()
        if not text:
            raise ValueError("The local LLM returned an empty explanation. Try again.")
        return {"text": text, "suggestions": suggestions, "model": LLM_MODEL,
                "source": "Aura local AI", "prediction": result["prediction"]}
    except (HTTPError, URLError, TimeoutError, OSError) as error:
        raise RuntimeError("Local LLM unavailable. Start the demo with: uv run python demo.py") from error
