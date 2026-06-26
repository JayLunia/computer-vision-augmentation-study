
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def run(config_path: str = "configs/default.yaml") -> None:
    cfg = load_config(config_path)
    rng = np.random.default_rng(cfg.get("seed", 42))
    x = rng.normal(size=(120, 32))
    y = (x[:, :4].mean(axis=1) > 0).astype(int)
    model = RandomForestClassifier(random_state=cfg.get("seed", 42)).fit(x, y)
    preds = model.predict(x)
    report = Path("reports")
    report.mkdir(exist_ok=True)
    pd.DataFrame({"metric": ["accuracy"], "value": [accuracy_score(y, preds)]}).to_csv(report / "metrics.csv", index=False)
    pd.DataFrame({"feature": range(32), "importance": model.feature_importances_}).to_csv(report / "feature_importance.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    run(parser.parse_args().config)
