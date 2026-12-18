"""Evaluate the frozen-ResNet logistic baseline without touching existing artifacts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from triage import calibration as cal  # noqa: E402

BAND_LO, BAND_HI = 0.20, 0.80
TARGET_SPEC = 0.90
N_BOOT = 2000


def score(probs, labels):
    r = cal.classification_report(probs, labels, 0.5)
    return {
        "auroc": cal.auroc(probs, labels),
        "accuracy": r["accuracy"],
        "sensitivity": r["sensitivity"],
        "specificity": r["specificity"],
        "precision": r["precision"],
        "f1": r["f1"],
        "ece": cal.ece(probs, labels),
        "brier": cal.brier(probs, labels),
        "nll": cal.nll(np.log(np.clip(probs, 1e-12, 1 - 1e-12) /
                              np.clip(1 - probs, 1e-12, 1)), labels),
        "confusion": {k: r[k] for k in ("tp", "fp", "tn", "fn")},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/baseline-only")
    ap.add_argument("--bootstrap", type=int, default=N_BOOT)
    args = ap.parse_args()

    run = Path(args.run)
    z = np.load(run / "predictions.npz")
    yv = z["val_labels"].astype(int).reshape(-1)
    yt = z["test_labels"].astype(int).reshape(-1)
    lv = z["val_logits"].astype(float).reshape(-1)
    lt = z["test_logits"].astype(float).reshape(-1)

    # Fit calibration only on validation; test is held out for final scoring.
    temperature = cal.fit_temperature(lv, yv)
    pv = cal.sigmoid(lv / temperature)
    pt = cal.sigmoid(lt / temperature)
    raw_t = cal.sigmoid(lt)

    test = score(pt, yt)
    test["uncalibrated"] = {
        "ece": cal.ece(raw_t, yt),
        "brier": cal.brier(raw_t, yt),
        "nll": cal.nll(lt, yt),
    }

    triage = cal.selective_report(pt, yt, BAND_LO, BAND_HI)
    threshold = cal.threshold_for_specificity(pv, yv, TARGET_SPEC)
    high_spec = cal.classification_report(pt, yt, threshold)

    ci = {}
    for name, fn in {
        "auroc": cal.auroc,
        "accuracy": lambda p, y: np.mean((p >= 0.5) == y),
        "sensitivity": lambda p, y: cal.classification_report(p, y, 0.5)["sensitivity"],
        "specificity": lambda p, y: cal.classification_report(p, y, 0.5)["specificity"],
        "ece": cal.ece,
        "brier": cal.brier,
    }.items():
        ci[name] = cal.bootstrap_ci(fn, pt, yt, n_boot=args.bootstrap, seed=0)

    result = {
        "method": "frozen_imagenet_resnet18_logistic_regression",
        "validation": {
            "n": int(len(yv)),
            "pneumonia_share": float(yv.mean()),
            "temperature": temperature,
            "metrics": score(pv, yv),
            "nll_before_calibration": cal.nll(lv, yv),
            "nll_after_calibration": cal.nll(lv, yv, temperature),
        },
        "test": {
            "n": int(len(yt)),
            "pneumonia_share": float(yt.mean()),
            "metrics": test,
            "ci95_percentile_bootstrap": ci,
            "triage_band": {"low": BAND_LO, "high": BAND_HI, **triage},
            "high_specificity_point": {
                "threshold_selected_on_validation": threshold,
                "target_specificity_on_validation": TARGET_SPEC,
                "test_sensitivity": high_spec["sensitivity"],
                "test_specificity": high_spec["specificity"],
                "test_confusion": {k: high_spec[k] for k in ("tp", "fp", "tn", "fn")},
            },
        },
        "note": (
            "Research evaluation on PneumoniaMNIST test split only; not clinical validation "
            "and not evidence of safety for diagnosis."
        ),
    }

    # Keep every new output inside the baseline run folder.
    (run / "baseline_metrics.json").write_text(json.dumps(result, indent=2))
    (run / "baseline_calibration.json").write_text(json.dumps({
        "temperature": temperature,
        "band_lo": BAND_LO,
        "band_hi": BAND_HI,
        "high_sensitivity_threshold": float(threshold),
        "model": "frozen_imagenet_resnet18_logistic_regression",
    }, indent=2))
    np.savez_compressed(
        run / "baseline_eval_arrays.npz",
        val_prob=pv, test_prob=pt, test_prob_raw=raw_t,
        val_labels=yv, test_labels=yt,
    )

    m = test
    print(f"Temperature fitted on validation: {temperature:.4f}")
    print(f"Validation NLL: {result['validation']['nll_before_calibration']:.4f} -> "
          f"{result['validation']['nll_after_calibration']:.4f}")
    print(f"TEST AUROC: {m['auroc']:.4f}  Accuracy: {m['accuracy']:.4f}")
    print(f"Sensitivity: {m['sensitivity']:.4f}  Specificity: {m['specificity']:.4f}")
    print(f"F1: {m['f1']:.4f}  ECE: {m['ece']:.4f}  Brier: {m['brier']:.4f}")
    print(f"95% bootstrap CI: {json.dumps(ci)}")
    print(f"Triage coverage: {triage['coverage']:.3f}; selective accuracy: "
          f"{triage['selective_accuracy']:.4f}; referred: {triage['referred']}")
    print(f"High-specificity threshold from validation: {threshold:.6f}; "
          f"test sensitivity: {high_spec['sensitivity']:.4f}; "
          f"test specificity: {high_spec['specificity']:.4f}")
    print(f"Saved results under: {run}")


if __name__ == "__main__":
    main()
