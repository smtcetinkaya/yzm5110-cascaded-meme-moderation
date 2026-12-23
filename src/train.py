"""Multi-seed training loop, validation selection, post-hoc temperature scaling, and checkpointing."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models import BCIMFusion, TemperatureScaler, build_model
from src.utils import (
    compute_classification_metrics,
    ensure_dir,
    set_seed,
    setup_logger,
)

ALL_NEURAL_MODELS = [
    "TextOnly",
    "ImageOnly",
    "NaiveConcat",
    "InteractionOnly",
    "BCIM_NoModDrop",
    "BCIM_Full",
]


def _make_loader(
    split_data: Dict[str, torch.Tensor],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    ds = TensorDataset(
        split_data["text_embeds"],
        split_data["image_embeds"],
        split_data["labels"],
        split_data["has_text"],
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=gen if shuffle else None,
        drop_last=False,
    )


@torch.inference_mode()
def predict_logits(
    model: nn.Module,
    text_embeds: torch.Tensor,
    image_embeds: torch.Tensor,
    has_text: Optional[torch.Tensor] = None,
    has_image: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 256,
    return_gate: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Run batched inference on cached embeddings; optionally return BCIM gate weights."""
    device = device or next(model.parameters()).device
    model.eval()
    n = text_embeds.shape[0]
    logits_list: List[np.ndarray] = []
    gates_list: List[np.ndarray] = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        ht = text_embeds[start:end].to(device)
        hv = image_embeds[start:end].to(device)
        mt = has_text[start:end].to(device) if has_text is not None else None
        mv = has_image[start:end].to(device) if has_image is not None else None

        if return_gate and isinstance(model, BCIMFusion):
            out, g = model(ht, hv, has_text=mt, has_image=mv, return_gate=True)
            gates_list.append(g.cpu().numpy())
        else:
            out = model(ht, hv, has_text=mt, has_image=mv)
        logits_list.append(out.cpu().numpy())

    logits = np.concatenate(logits_list, axis=0)
    gates = np.concatenate(gates_list, axis=0) if gates_list else None
    return logits, gates


def train_single_model(
    model_name: str,
    seed: int,
    splits: Dict[str, Dict[str, torch.Tensor]],
    cfg: Dict[str, Any],
    device: torch.device,
    smoke_test: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Train one model for one seed, select best val Macro-F1 checkpoint, and fit temperature."""
    logger = logger or setup_logger()
    set_seed(seed)

    train_cfg = cfg["training"]
    epochs = int(train_cfg["smoke_epochs"] if smoke_test else train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg["weight_decay"])
    patience = int(train_cfg["early_stopping_patience"])
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))

    train_data = splits["train"]
    val_data = splits["val"]

    train_labels = train_data["labels"].numpy()
    n_pos = int(np.sum(train_labels == 1))
    n_neg = int(np.sum(train_labels == 0))
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)

    model = build_model(model_name, cfg).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    train_loader = _make_loader(train_data, batch_size=batch_size, shuffle=True, seed=seed)

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0
    val_y = val_data["labels"].numpy()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_items = 0

        for ht, hv, y, mt in train_loader:
            ht = ht.to(device)
            hv = hv.to(device)
            y_f = y.to(device=device, dtype=torch.float32)
            mt = mt.to(device)

            optimizer.zero_grad()
            logits = model(ht, hv, has_text=mt)
            loss = criterion(logits, y_f)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total_loss += float(loss.item()) * len(y)
            total_items += len(y)

        scheduler.step()

        # Validation evaluation
        val_logits, _ = predict_logits(
            model,
            val_data["text_embeds"],
            val_data["image_embeds"],
            has_text=val_data["has_text"],
            device=device,
        )
        val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -40.0, 40.0)))
        val_metrics = compute_classification_metrics(
            val_y, val_probs, n_bins=int(cfg["cascade"]["ece_bins"])
        )

        if val_metrics["macro_f1"] > best_val_f1 + 1e-5:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)

    # Fit post-hoc Temperature Scaling on validation logits
    val_logits_best, _ = predict_logits(
        model,
        val_data["text_embeds"],
        val_data["image_embeds"],
        has_text=val_data["has_text"],
        device=device,
    )
    scaler = TemperatureScaler(init_temp=1.0).to(device)
    temperature = scaler.fit(
        torch.tensor(val_logits_best, dtype=torch.float32),
        val_data["labels"].float(),
    )

    ckpt_dir = ensure_dir(cfg["project"]["checkpoints_dir"])
    suffix = "_smoke" if smoke_test else ""
    ckpt_path = ckpt_dir / f"{model_name}_seed{seed}{suffix}.pt"
    torch.save(
        {
            "model_name": model_name,
            "seed": seed,
            "state_dict": best_state,
            "temperature": temperature,
            "best_val_macro_f1": best_val_f1,
            "best_epoch": best_epoch,
            "pos_weight": float(pos_weight.item()),
        },
        ckpt_path,
    )

    logger.info(
        "[Seed %d] %-16s | best_epoch=%2d | val_macro_f1=%.4f | T=%.3f | ckpt=%s",
        seed,
        model_name,
        best_epoch,
        best_val_f1,
        temperature,
        ckpt_path.name,
    )

    return {
        "model": model,
        "temperature": temperature,
        "best_val_macro_f1": best_val_f1,
        "best_epoch": best_epoch,
        "ckpt_path": str(ckpt_path),
        "val_logits": val_logits_best,
    }


def train_all_models_multiseed(
    splits: Dict[str, Dict[str, torch.Tensor]],
    cfg: Dict[str, Any],
    device: torch.device,
    smoke_test: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Dict[int, Dict[str, Dict[str, Any]]]:
    """Train all 6 neural model architectures across configured seeds."""
    logger = logger or setup_logger()
    seeds = [cfg["project"]["seeds"][0]] if smoke_test else [int(s) for s in cfg["project"]["seeds"]]

    trained: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for seed in seeds:
        trained[seed] = {}
        logger.info("=" * 68)
        logger.info("Training all models for seed=%d (smoke_test=%s)", seed, smoke_test)
        logger.info("=" * 68)
        for model_name in ALL_NEURAL_MODELS:
            trained[seed][model_name] = train_single_model(
                model_name=model_name,
                seed=seed,
                splits=splits,
                cfg=cfg,
                device=device,
                smoke_test=smoke_test,
                logger=logger,
            )

    return trained
