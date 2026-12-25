"""Regenerate every metric in reports/.

    python evaluate.py            # about 5-10 minutes on a laptop CPU
    python evaluate.py --quick    # a few seconds, for checking the install
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import pipeline as p

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out) if args.out else ROOT / ("reports_smoke" if args.quick else "reports")
    out.mkdir(parents=True, exist_ok=True)
    epochs = 3 if args.quick else 500

    df = p.load(ROOT / "data" / "energy_efficiency.csv")
    train, val, test = p.random_split(df)

    # Validation decides. Test scores are not computed for the candidates.
    rows, best = [], {}
    for name, layers in p.ARCHITECTURES.items():
        predict, hist = p.fit_mlp(train, val, layers, epochs=epochs, **p.BASE)
        rows.append({"stage": "1 architecture", "model": f"{name} {layers}", "epochs": len(hist["loss"]),
                     "val_RMSE": p.score(val[p.TARGET], predict(val))["RMSE"]})
        best[name] = rows[-1]["val_RMSE"]
        print(rows[-1], flush=True)
    layers = p.ARCHITECTURES[min(best, key=best.get)]
    settings_by_name = {}
    for name, change in p.TUNING.items():
        settings = {**p.BASE, **change}
        predict, hist = p.fit_mlp(train, val, layers, epochs=epochs, **settings)
        rows.append({"stage": "2 tuning", "model": name, "epochs": len(hist["loss"]),
                     "val_RMSE": p.score(val[p.TARGET], predict(val))["RMSE"]})
        settings_by_name[name] = (settings, rows[-1]["val_RMSE"])
        print(rows[-1], flush=True)
    settings, tuned = min(settings_by_name.values(), key=lambda t: t[1])
    if min(best.values()) <= tuned:
        settings = p.BASE
    pd.DataFrame(rows).round(4).to_csv(out / "validation_experiments.csv", index=False)

    # Final comparison on the random split, with five network initialisations.
    dev = pd.concat([train, val])
    y = test[p.TARGET]
    results = [{"model": "Mean baseline", **p.score(y, np.full(len(y), dev[p.TARGET].mean()))},
               {"model": "Linear regression", **p.score(y, p.linear_model().fit(dev[p.FEATURES], dev[p.TARGET]).predict(test[p.FEATURES]))},
               {"model": "Random forest", **p.score(y, p.forest_model().fit(dev[p.FEATURES], dev[p.TARGET]).predict(test[p.FEATURES]))}]
    seeds = []
    for s in range(p.SEED, p.SEED + (2 if args.quick else 5)):
        predict, _ = p.fit_mlp(train, val, layers, epochs=epochs, seed=s, **settings)
        pred = predict(test)
        seeds.append({"seed": s, **p.score(y, pred)})
        if s == p.SEED:
            test.assign(predicted=pred.round(3))[p.FEATURES + [p.TARGET, "predicted"]].to_csv(
                out / "test_predictions.csv", index=False)
    seeds = pd.DataFrame(seeds)
    seeds.round(4).to_csv(out / "seed_stability.csv", index=False)
    results.append({"model": f"Neural network (mean of {len(seeds)} seeds)", **seeds[["RMSE", "MAE", "R2"]].mean()})
    pd.DataFrame(results).round(4).to_csv(out / "test_metrics_random_split.csv", index=False)

    # Harder question: how good is it on building shapes it has never seen?
    fold_rows, oof = [], []
    for i, (held, tr, te) in enumerate(p.grouped_folds(df)):
        inner_tr, inner_va = train_test_split(tr, test_size=0.20, random_state=p.SEED)
        predict, _ = p.fit_mlp(inner_tr, inner_va, layers, epochs=epochs, **settings)
        preds = {"Mean baseline": np.full(len(te), tr[p.TARGET].mean()),
                 "Linear regression": p.linear_model().fit(tr[p.FEATURES], tr[p.TARGET]).predict(te[p.FEATURES]),
                 "Random forest": p.forest_model().fit(tr[p.FEATURES], tr[p.TARGET]).predict(te[p.FEATURES]),
                 "Neural network": predict(te)}
        for name, pr in preds.items():
            fold_rows.append({"fold": i + 1, "held_out_compactness": " & ".join(held), "model": name,
                              **p.score(te[p.TARGET], pr)})
            oof.append(pd.DataFrame({"model": name, "y": te[p.TARGET], "p": pr}))
        print("grouped fold", i + 1, "done", flush=True)
    pd.DataFrame(fold_rows).round(4).to_csv(out / "unseen_shape_folds.csv", index=False)
    pooled = pd.concat(oof)
    pd.DataFrame([{"model": m, **p.score(g["y"], g["p"])} for m, g in pooled.groupby("model", sort=False)]).round(4).to_csv(
        out / "test_metrics_unseen_shapes.csv", index=False)

    import sklearn
    import tensorflow as tf
    summary = {"rows": len(df), "split": {"train": len(train), "validation": len(val), "test": len(test)},
               "selected_layers": layers, "selected_settings": settings, "seed": p.SEED,
               "versions": {"python": platform.python_version(), "tensorflow": tf.__version__,
                            "scikit-learn": sklearn.__version__}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for f in ("validation_experiments", "test_metrics_random_split", "seed_stability", "test_metrics_unseen_shapes"):
        print(f"\n== {f}\n{pd.read_csv(out / (f + '.csv')).to_string(index=False)}")


if __name__ == "__main__":
    main()
