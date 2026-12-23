"""Utility functions: reproducibility seeding, classification/calibration metrics, and I/O."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def setup_logger(name: str = "yzm5110", level: int = logging.INFO) -> logging.Logger:
    """Create or return a clean formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA device if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it does not exist and return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_json(data: Any, path: str | Path) -> None:
    """Save JSON with clean indentation and NumPy/Path support."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)


def load_json(path: str | Path) -> Any:
    """Load JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> Tuple[float, Dict[str, List[float]]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bins.

    Uses top-label confidence c = max(p, 1 - p) and correctness 1[y_hat == y_true],
    standard for binary & multiclass calibration evaluation (Guo et al., 2017).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    preds = (y_prob >= 0.5).astype(np.int64)
    confidences = np.maximum(y_prob, 1.0 - y_prob)
    accuracies = (preds == y_true).astype(np.float64)

    # Confidence for binary classification lives in [0.5, 1.0], but we keep standard
    # [0.0, 1.0] bin grid (or focus bins on [0.5, 1.0] when plotting).
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    bin_confs: List[float] = []
    bin_accs: List[float] = []
    bin_counts: List[int] = []
    bin_centers: List[float] = []

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)

        count = int(np.sum(mask))
        bin_counts.append(count)
        bin_centers.append(float((low + high) / 2.0))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / max(n, 1)) * abs(avg_acc - avg_conf)
            bin_confs.append(avg_conf)
            bin_accs.append(avg_acc)
        else:
            bin_confs.append(0.0)
            bin_accs.append(0.0)

    reliability = {
        "bin_edges": bin_edges.tolist(),
        "bin_centers": bin_centers,
        "bin_confidences": bin_confs,
        "bin_accuracies": bin_accs,
        "bin_counts": bin_counts,
        "ece": float(ece),
    }
    return float(ece), reliability


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_bins: int = 15,
) -> Dict[str, float]:
    """Compute full suite of binary classification and calibration metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob >= threshold).astype(np.int64)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    off_f1 = float(f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0))
    off_recall = float(recall_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0))
    off_prec = float(precision_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))

    if len(np.unique(y_true)) > 1:
        auroc = float(roc_auc_score(y_true, y_prob))
        nll = float(log_loss(y_true, y_prob, labels=[0, 1]))
    else:
        auroc = float("nan")
        nll = float("nan")

    brier = float(np.mean((y_prob - y_true) ** 2))
    ece, _ = compute_ece(y_true, y_prob, n_bins=n_bins)

    return {
        "macro_f1": macro_f1,
        "offensive_f1": off_f1,
        "offensive_recall": off_recall,
        "offensive_precision": off_prec,
        "accuracy": acc,
        "auroc": auroc,
        "ece": ece,
        "nll": nll,
        "brier_score": brier,
    }


def aggregate_seed_metrics(
    per_seed_dicts: List[Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    """Aggregate a list of metric dicts across seeds into mean and sample/pop std."""
    if not per_seed_dicts:
        return {}
    keys = list(per_seed_dicts[0].keys())
    agg: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [
            float(d[k])
            for d in per_seed_dicts
            if k in d and d[k] is not None and not np.isnan(d[k])
        ]
        if vals:
            agg[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "values": vals,
            }
        else:
            agg[k] = {"mean": float("nan"), "std": float("nan"), "values": []}
    return agg


def format_mean_std(mean: float, std: float, pct: bool = False, decimals: int = 4) -> str:
    """Format mean ± std cleanly for Markdown and LaTeX tables."""
    if np.isnan(mean):
        return "N/A"
    if pct:
        return f"{mean * 100:.2f} ± {std * 100:.2f}%"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count total, trainable, and frozen parameters of a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "frozen": int(total - trainable),
    }


def get_file_size_mb(path: str | Path) -> float:
    """Return file size in megabytes."""
    p = Path(path)
    if not p.exists():
        return 0.0
    return float(os.path.getsize(p) / (1024 * 1024))
