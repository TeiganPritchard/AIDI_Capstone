"""Freeze run 355 and verified example inputs for a reproducible teacher demo."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from experiments import PROJECT
from models.evaluation import temperature_softmax
from predictor import load_model


def main():
    model = load_model(355)
    raw = pd.read_csv(PROJECT / "src/Dataset/RawData.csv")
    names = [f["name"] for f in model.fields]
    development, _ = train_test_split(
        raw[names], test_size=0.3, stratify=raw.injury_occurred, random_state=42,
    )
    complete = development.dropna().round(2)
    probabilities = temperature_softmax(model.pipeline.predict_proba(complete), model.temperature)[:, 1]
    presets = {}
    for label, target in [("Low Risk", 0.06), ("High Risk", 0.80)]:
        chosen = int(np.argmin(abs(probabilities - target)))
        values = {name: float(value) for name, value in complete.iloc[chosen].items()}
        result = model.predict(values)
        assert result["prediction"] == label
        presets[label] = values
        print(label, result["probabilities"])
    destination = PROJECT / "demo_model"
    destination.mkdir(exist_ok=True)
    model.pipeline[-1].save_model(destination / "model.ubj")
    metadata = model.schema() | {
        "temperature": float(model.temperature), "presets": presets,
        "calibration_fraction": 0.1,
        "source_run": 355,
        "training_data_sha256": hashlib.sha256((PROJECT / "src/Dataset/RawData.csv").read_bytes()).hexdigest(),
        "metrics": {"cv_brier": 0.08770265660276144, "cv_macro_f1": 0.7243788834578012},
    }
    metadata["model_sha256"] = hashlib.sha256((destination / "model.ubj").read_bytes()).hexdigest()
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Frozen demo model exported to", destination)


if __name__ == "__main__":
    main()
