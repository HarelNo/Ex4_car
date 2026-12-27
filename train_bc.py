"""
Train the Behavioral Cloning Pilot (`train_bc.py`) from manual driving recordings.

Reads `raw.mp4` + `commands.csv` from one or more recording folders in `logs/`,
extracts color-agnostic `48x24` ridge road masks, applies:
  1. Horizontal-flip symmetry augmentation (`fliplr(grid), 100 - wheel`) -> zero L/R bias
  2. Horizontal-shift recovery augmentation (`±shift px` -> proportional steering correction)
and trains a fast 2-layer MLP (`1152 -> 64 ReLU -> 1 tanh`) in pure NumPy using Adam.

Run:
    python train_bc.py --runs logs\real_car_20261223_121517
    python train_bc.py --runs logs\real_car_20261223_121517 logs\real_car_NEW_LAP
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import List, Tuple

import cv2
import numpy as np

from controller.bc_pilot import DEFAULT_MODEL_PATH, extract_bc_grid


def load_run(
    run_spec: str,
    roi_top_ratio: float = 0.65,
    roi_bottom_ratio: float = 0.96,
    grid_w: int = 48,
    grid_h: int = 24,
    label_smooth_frames: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load moving frames (`speed > 0`) from a run directory, optionally sliced as `dir@start:end`."""
    start_f, end_f = 0, None
    if "@" in run_spec:
        run_dir, sl = run_spec.rsplit("@", 1)
        parts = sl.split(":")
        start_f = int(parts[0]) if parts[0] else 0
        end_f = int(parts[1]) if len(parts) > 1 and parts[1] else None
    else:
        run_dir = run_spec

    csv_path = os.path.join(run_dir, "commands.csv")
    vid_path = os.path.join(run_dir, "raw.mp4")
    if not os.path.exists(csv_path) or not os.path.exists(vid_path):
        raise FileNotFoundError(f"Missing raw.mp4 or commands.csv in {run_dir}")

    with open(csv_path, "r", newline="") as f:
        rows = list(csv.reader(f))[1:]
    wheels = np.array([float(r[2]) for r in rows], dtype=np.float32)
    speeds = np.array([float(r[3]) for r in rows], dtype=np.float32)

    if label_smooth_frames > 1:
        k = np.ones(label_smooth_frames, dtype=np.float32) / float(label_smooth_frames)
        wheels_smooth = np.convolve(wheels, k, mode="same")
    else:
        wheels_smooth = wheels

    cap = cv2.VideoCapture(vid_path)
    grids: List[np.ndarray] = []
    targets: List[float] = []
    idx = 0
    max_idx = min(len(wheels), end_f) if end_f is not None else len(wheels)
    while idx < max_idx:
        ok, frame = cap.read()
        if not ok:
            break
        if idx >= start_f and speeds[idx] > 0.0:
            grid, _ = extract_bc_grid(
                frame,
                roi_top_ratio=roi_top_ratio,
                roi_bottom_ratio=roi_bottom_ratio,
                grid_w=grid_w,
                grid_h=grid_h,
            )
            grids.append(grid)
            targets.append(float(wheels_smooth[idx]))
        idx += 1
    cap.release()

    X = np.stack(grids, axis=0)  # (N, H, W)
    y = (np.array(targets, dtype=np.float32) - 50.0) / 50.0  # [-1, +1]
    return X, y


def augment_dataset(
    X: np.ndarray,
    y: np.ndarray,
    shift_px_list: Tuple[int, ...] = (-2, -1, 0, 1, 2),
    shift_steer_gain: float = 0.11,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    1. Horizontal flip (exact L/R symmetry)
    2. Horizontal pixel shift with recovery steering target (PilotNet trick):
       If the road shifts RIGHT in the image (+dx), the car is too far LEFT,
       so it must steer RIGHT (+dx * shift_steer_gain).
    """
    # Step 1: Horizontal flip symmetry
    X_flip = X[:, :, ::-1]
    y_flip = -y
    X_base = np.concatenate([X, X_flip], axis=0)
    y_base = np.concatenate([y, y_flip], axis=0)

    # Step 2: Horizontal shift recovery augmentation
    X_aug_list = []
    y_aug_list = []
    for dx in shift_px_list:
        if dx == 0:
            X_aug_list.append(X_base)
            y_aug_list.append(y_base)
        else:
            shifted = np.zeros_like(X_base)
            if dx > 0:
                shifted[:, :, dx:] = X_base[:, :, :-dx]
            else:
                shifted[:, :, :dx] = X_base[:, :, -dx:]
            y_shifted = np.clip(y_base + dx * shift_steer_gain, -1.0, 1.0)
            X_aug_list.append(shifted)
            y_aug_list.append(y_shifted)

    X_all = np.concatenate(X_aug_list, axis=0)
    y_all = np.concatenate(y_aug_list, axis=0)
    return X_all, y_all


def train_mlp(
    X_grid: np.ndarray,
    y: np.ndarray,
    hidden_dim: int = 64,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 4e-3,
    weight_decay: float = 2e-3,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Train a 2-layer MLP (`D -> hidden_dim ReLU -> 1 tanh`) with Adam + cosine LR."""
    rng = np.random.default_rng(seed)
    N = X_grid.shape[0]
    D = X_grid.shape[1] * X_grid.shape[2]
    X = X_grid.reshape(N, D).astype(np.float32)
    y_col = y.reshape(N, 1).astype(np.float32)

    # He initialization for W1, Xavier for W2
    W1 = (rng.standard_normal((D, hidden_dim)) * np.sqrt(2.0 / D)).astype(np.float32)
    b1 = np.zeros((1, hidden_dim), dtype=np.float32)
    W2 = (rng.standard_normal((hidden_dim, 1)) * np.sqrt(1.0 / hidden_dim)).astype(np.float32)
    b2 = np.zeros((1, 1), dtype=np.float32)

    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    for ep in range(epochs):
        # Cosine learning rate schedule
        ep_lr = lr * 0.5 * (1.0 + np.cos(np.pi * ep / float(epochs)))
        perm = rng.permutation(N)

        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            xb = X[idx]
            yb = y_col[idx]
            B = float(len(idx))

            # Forward
            z1 = xb @ W1 + b1
            h1 = np.maximum(0.0, z1)
            z2 = h1 @ W2 + b2
            pred = np.tanh(z2)

            # MSE loss gradient (extra weight on turns so corners reach full lock!)
            w_sample = 1.0 + 1.2 * np.abs(yb)
            diff = (pred - yb) * w_sample
            dz2 = (2.0 / B) * diff * (1.0 - pred * pred)

            gW2 = h1.T @ dz2 + weight_decay * W2
            gb2 = np.sum(dz2, axis=0, keepdims=True)
            dh1 = dz2 @ W2.T
            dz1 = dh1 * (z1 > 0.0)
            gW1 = xb.T @ dz1 + weight_decay * W1
            gb1 = np.sum(dz1, axis=0, keepdims=True)

            # Adam update
            step += 1
            grads = [gW1, gb1, gW2, gb2]
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1.0 - beta1) * g
                v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
                m_hat = m[i] / bc1
                v_hat = v[i] / bc2
                p -= ep_lr * m_hat / (np.sqrt(v_hat) + eps)

    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def evaluate_mlp(weights: dict[str, np.ndarray], X_grid: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    X = X_grid.reshape(X_grid.shape[0], -1)
    h1 = np.maximum(0.0, X @ weights["W1"] + weights["b1"])
    pred = np.tanh(h1 @ weights["W2"] + weights["b2"]).reshape(-1)
    pred_w = 50.0 + 50.0 * pred
    true_w = 50.0 + 50.0 * y_true
    mae = float(np.mean(np.abs(pred_w - true_w)))
    corr = float(np.corrcoef(pred, y_true)[0, 1]) if np.std(pred) > 1e-6 else 0.0
    turns = np.abs(y_true) >= 0.4
    turn_agree = float(np.mean(np.sign(pred[turns]) == np.sign(y_true[turns])) * 100.0) if np.any(turns) else 0.0
    wrong = int(np.sum(np.sign(pred[turns]) == -np.sign(y_true[turns]))) if np.any(turns) else 0
    return {
        "mae": mae,
        "corr": corr,
        "turn_agree": turn_agree,
        "wrong": wrong,
        "n_turns": int(np.sum(turns)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Behavioral Cloning Pilot from manual recordings")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=[r"logs\real_car_20261223_121517"],
        help="One or more manual recording directories in logs/",
    )
    parser.add_argument("--out", type=str, default=DEFAULT_MODEL_PATH, help="Output .npz model path")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50)")
    parser.add_argument("--hidden", type=int, default=64, help="Hidden layer units (default: 64)")
    args = parser.parse_args()

    X_list, y_list = [], []
    for run_dir in args.runs:
        Xr, yr = load_run(run_dir)
        print(f"Loaded {run_dir}: {len(Xr)} moving frames")
        X_list.append(Xr)
        y_list.append(yr)

    X_raw = np.concatenate(X_list, axis=0)
    y_raw = np.concatenate(y_list, axis=0)

    # 1. Temporal holdout validation (train on first 65%, evaluate on unseen last 35%)
    split = int(len(X_raw) * 0.65)
    X_tr_aug, y_tr_aug = augment_dataset(X_raw[:split], y_raw[:split])
    val_weights = train_mlp(X_tr_aug, y_tr_aug, hidden_dim=args.hidden, epochs=args.epochs)
    val_m = evaluate_mlp(val_weights, X_raw[split:], y_raw[split:])
    print(
        f"Unseen Holdout Lap ({len(X_raw) - split} frames): "
        f"turn_agree={val_m['turn_agree']:.1f}% | wrong={val_m['wrong']}/{val_m['n_turns']} | "
        f"corr={val_m['corr']:+.3f} | MAE={val_m['mae']:.1f}%"
    )

    # 2. Final model trained on 100% of clean manual frames + augmentation
    X_full_aug, y_full_aug = augment_dataset(X_raw, y_raw)
    print(f"Training final BC model on {len(X_full_aug)} augmented frames ({args.epochs} epochs)...")
    final_weights = train_mlp(X_full_aug, y_full_aug, hidden_dim=args.hidden, epochs=args.epochs)
    full_m = evaluate_mlp(final_weights, X_raw, y_raw)
    print(
        f"Full-set fit ({len(X_raw)} frames): "
        f"turn_agree={full_m['turn_agree']:.1f}% | corr={full_m['corr']:+.3f} | MAE={full_m['mae']:.1f}%"
    )

    np.savez_compressed(
        args.out,
        W1=final_weights["W1"],
        b1=final_weights["b1"],
        W2=final_weights["W2"],
        b2=final_weights["b2"],
        grid_w=np.int32(48),
        grid_h=np.int32(24),
        roi_top_ratio=np.float32(0.65),
        roi_bottom_ratio=np.float32(0.96),
    )
    print(f"Saved Behavioral Cloning model -> {args.out}")


if __name__ == "__main__":
    main()
