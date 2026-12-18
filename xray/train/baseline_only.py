"""CPU-friendly frozen-ResNet18 + logistic-regression baseline.

Does not modify project source or existing artifacts. Writes all outputs to --out.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from resnet import TriageNet


def log(msg):
    print(msg, flush=True)


def extract_features(model, images, batch_size, device):
    feats = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            a = np.asarray(images[start:start + batch_size])
            x = torch.from_numpy(a).to(device=device, dtype=torch.float32).unsqueeze(1).div_(255.0)
            fmap = model.features(x)
            pooled = fmap.mean(dim=(2, 3))
            feats.append(pooled.cpu())
            if (start // batch_size) % 20 == 0:
                log(f"  features: {min(start + len(a), len(images))}/{len(images)}")
    return torch.cat(feats, dim=0)


def fit_logistic(x_train, y_train, x_val, y_val, lambdas):
    mu = x_train.mean(0)
    sd = x_train.std(0, unbiased=False).clamp_min(1e-6)
    xt = (x_train - mu) / sd
    xv = (x_val - mu) / sd
    yt = y_train.float().reshape(-1)
    yv = y_val.float().reshape(-1)
    best = None
    for lam in lambdas:
        w = torch.zeros(xt.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=300,
                                line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(xt @ w + b, yt) + lam * w.square().sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            val_logits = xv @ w + b
            val_nll = F.binary_cross_entropy_with_logits(val_logits, yv).item()
        log(f"  lambda={lam:g} val_nll={val_nll:.5f}")
        if best is None or val_nll < best["val_nll"]:
            best = {"w": w.detach().clone(), "b": b.detach().clone(),
                    "val_nll": val_nll, "lambda": float(lam), "mu": mu, "sd": sd}
    # Convert standardized logistic weights back to the raw pooled-feature space.
    raw_w = best["w"] / best["sd"]
    raw_b = best["b"] - (best["w"] * best["mu"] / best["sd"]).sum()
    return raw_w, raw_b, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pneumoniamnist_128.npz")
    ap.add_argument("--weights", default="data/resnet18-f37072fd.pth")
    ap.add_argument("--out", default="runs/baseline-only")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    log("Loading dataset and ImageNet ResNet-18 weights...")
    data = np.load(args.data)
    model = TriageNet().to(device)
    model.trunk.load_imagenet(args.weights)
    for p in model.parameters():
        p.requires_grad_(False)

    log("Extracting frozen features (CPU; this may take a while)...")
    xtr = extract_features(model, data["train_images"], args.batch, device)
    xva = extract_features(model, data["val_images"], args.batch, device)
    xte = extract_features(model, data["test_images"], args.batch, device)
    ytr = torch.from_numpy(np.asarray(data["train_labels"]).reshape(-1)).float()
    yva = torch.from_numpy(np.asarray(data["val_labels"]).reshape(-1)).float()
    yte = torch.from_numpy(np.asarray(data["test_labels"]).reshape(-1)).float()

    log("Fitting logistic regression and selecting regularization on validation set...")
    raw_w, raw_b, chosen = fit_logistic(
        xtr, ytr, xva, yva, [1e-4, 1e-3, 1e-2, 1e-1]
    )
    with torch.no_grad():
        model.head.weight.copy_(raw_w.reshape(1, -1))
        model.head.bias.copy_(raw_b.reshape(1))

    # Save raw predictions for a later, separate evaluation/calibration step.
    with torch.inference_mode():
        train_logits = xtr @ raw_w + raw_b
        val_logits = xva @ raw_w + raw_b
        test_logits = xte @ raw_w + raw_b
    np.savez_compressed(
        out / "predictions.npz",
        train_logits=train_logits.numpy(), train_labels=ytr.numpy(),
        val_logits=val_logits.numpy(), val_labels=yva.numpy(),
        test_logits=test_logits.numpy(), test_labels=yte.numpy(),
    )

    model.eval()
    dummy = torch.zeros(1, 1, 128, 128, dtype=torch.float32)
    onnx_path = out / "triage.onnx"
    log("Exporting ONNX with outputs: logit, cam...")
    torch.onnx.export(
        model, dummy, str(onnx_path), opset_version=17,
        input_names=["image"], output_names=["logit", "cam"],
        dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}, "cam": {0: "batch"}},
        dynamo=False,
    )

    import onnx
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sample = np.zeros((1, 1, 128, 128), dtype=np.float32)
    ort_logit, ort_cam = sess.run(None, {"image": sample})
    if ort_logit.shape[0] != 1 or ort_cam.shape[-2:] != (7, 7):
        raise RuntimeError(f"Unexpected ONNX outputs: {ort_logit.shape}, {ort_cam.shape}")

    torch.save({"head_weight": raw_w, "head_bias": raw_b,
                "feature_mean": chosen["mu"], "feature_std": chosen["sd"]},
               out / "baseline_head.pt")
    record = {
        "method": "frozen_imagenet_resnet18_logistic_regression",
        "selected_lambda": chosen["lambda"],
        "validation_nll_uncalibrated": chosen["val_nll"],
        "train_count": int(len(ytr)), "validation_count": int(len(yva)),
        "test_count": int(len(yte)), "onnx_input": "image",
        "onnx_outputs": ["logit", "cam"], "cam_shape": [7, 7],
        "elapsed_seconds": round(time.time() - t0, 1),
        "note": "Not clinically validated. Calibrate and evaluate before any use.",
    }
    (out / "baseline_record.json").write_text(json.dumps(record, indent=2))
    log(json.dumps(record, indent=2))
    log(f"Done. New model saved at: {onnx_path}")


if __name__ == "__main__":
    main()
