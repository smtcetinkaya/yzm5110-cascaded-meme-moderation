"""Multimodal and unimodal classifiers, BCIM fusion, post-hoc Temperature Scaling, and Cascaded Router."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class TextOnlyClassifier(nn.Module):
    """Stage-1 fast text classifier on frozen MiniLM embeddings (384-d)."""

    def __init__(
        self,
        text_dim: int = 384,
        hidden_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        h_t: torch.Tensor,
        h_v: Optional[torch.Tensor] = None,
        has_text: Optional[torch.Tensor] = None,
        has_image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.net(h_t).squeeze(-1)


class ImageOnlyClassifier(nn.Module):
    """Unimodal visual baseline on frozen CLIP ViT-B/32 embeddings (512-d)."""

    def __init__(
        self,
        image_dim: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(image_dim),
            nn.Linear(image_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        h_t: Optional[torch.Tensor],
        h_v: torch.Tensor,
        has_text: Optional[torch.Tensor] = None,
        has_image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.net(h_v).squeeze(-1)


class NaiveConcatFusion(nn.Module):
    """Simple reference multimodal baseline: [h_t; h_v] -> 2-layer MLP."""

    def __init__(
        self,
        text_dim: int = 384,
        image_dim: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        in_dim = text_dim + image_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        h_t: torch.Tensor,
        h_v: torch.Tensor,
        has_text: Optional[torch.Tensor] = None,
        has_image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fused = torch.cat([h_t, h_v], dim=-1)
        return self.net(fused).squeeze(-1)


class InteractionOnlyFusion(nn.Module):
    """Ablation: shared projections + explicit interaction u = [z_t, z_v, z_t*z_v, |z_t-z_v|], no gate."""

    def __init__(
        self,
        text_dim: int = 384,
        image_dim: int = 512,
        proj_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.proj_t = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj_v = nn.Sequential(
            nn.LayerNorm(image_dim),
            nn.Linear(image_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(proj_dim * 4),
            nn.Linear(proj_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        h_t: torch.Tensor,
        h_v: torch.Tensor,
        has_text: Optional[torch.Tensor] = None,
        has_image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z_t = self.proj_t(h_t)
        z_v = self.proj_v(h_v)
        u = torch.cat([z_t, z_v, z_t * z_v, torch.abs(z_t - z_v)], dim=-1)
        return self.head(u).squeeze(-1)


class BCIMFusion(nn.Module):
    """Bidirectional Cross-Modal Interaction & Reliability Gate (BCIM) with Modality Dropout.

    1. Projects h_t (384) and h_v (512) into shared 256-d latent space (z_t, z_v).
    2. Applies stochastic Modality Dropout during training (and explicit missing-modality
       masking at inference when has_text / has_image is False).
    3. Computes explicit interaction & incongruity cues:
       u = [z_t, z_v, z_t * z_v, |z_t - z_v|] in R^1024.
    4. Computes learned reliability/modality gate:
       g = sigmoid(W_g u) in (0, 1)^256.
    5. Forms gated representation z_gated = g * z_t + (1 - g) * z_v, concatenated with
       [z_t * z_v, |z_t - z_v|] before classification head.
    """

    def __init__(
        self,
        text_dim: int = 384,
        image_dim: int = 512,
        proj_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.25,
        mod_drop_prob: float = 0.15,
    ) -> None:
        super().__init__()
        self.proj_dim = proj_dim
        self.mod_drop_prob = float(mod_drop_prob)

        self.proj_t = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj_v = nn.Sequential(
            nn.LayerNorm(image_dim),
            nn.Linear(image_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_layer = nn.Linear(proj_dim * 4, proj_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(proj_dim * 3),
            nn.Linear(proj_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        h_t: torch.Tensor,
        h_v: torch.Tensor,
        has_text: Optional[torch.Tensor] = None,
        has_image: Optional[torch.Tensor] = None,
        return_gate: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        batch_size = h_t.shape[0]
        device = h_t.device

        # Build explicit presence masks (1 = present, 0 = missing)
        t_mask = (
            has_text.to(device=device, dtype=h_t.dtype).unsqueeze(-1)
            if has_text is not None
            else torch.ones((batch_size, 1), device=device, dtype=h_t.dtype)
        )
        v_mask = (
            has_image.to(device=device, dtype=h_v.dtype).unsqueeze(-1)
            if has_image is not None
            else torch.ones((batch_size, 1), device=device, dtype=h_v.dtype)
        )

        # Modality Dropout during training (mutually exclusive: never drop both)
        if self.training and self.mod_drop_prob > 0.0:
            r = torch.rand((batch_size, 1), device=device)
            drop_t = r < self.mod_drop_prob
            drop_v = (r >= self.mod_drop_prob) & (r < 2.0 * self.mod_drop_prob)
            t_mask = t_mask * (~drop_t).to(h_t.dtype)
            v_mask = v_mask * (~drop_v).to(h_v.dtype)

        # Mask both raw inputs and projected latents so missing modalities emit exact zero cues
        z_t = self.proj_t(h_t * t_mask) * t_mask
        z_v = self.proj_v(h_v * v_mask) * v_mask

        prod = z_t * z_v
        diff = torch.abs(z_t - z_v)
        u = torch.cat([z_t, z_v, prod, diff], dim=-1)

        g = torch.sigmoid(self.gate_layer(u))
        z_gated = g * z_t + (1.0 - g) * z_v

        fused = torch.cat([z_gated, prod, diff], dim=-1)
        logits = self.head(fused).squeeze(-1)

        if return_gate:
            return logits, g
        return logits


class TemperatureScaler(nn.Module):
    """Post-hoc binary Temperature Scaling (Guo et al., 2017) minimizing validation NLL."""

    def __init__(self, init_temp: float = 1.0) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor([float(np.log(init_temp))], dtype=torch.float32))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temp).clamp(0.05, 10.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temp).clamp(0.05, 10.0)
        return logits / temp

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor) -> float:
        """Optimize scalar T > 0 on validation logits using L-BFGS on unweighted BCE NLL."""
        device = self.log_temp.device
        logits = val_logits.detach().to(device=device, dtype=torch.float32)
        labels = val_labels.detach().to(device=device, dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss()

        optimizer = torch.optim.LBFGS([self.log_temp], lr=0.05, max_iter=100, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = criterion(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        if not torch.isfinite(self.log_temp).all():
            with torch.no_grad():
                self.log_temp.zero_()
            adam = torch.optim.Adam([self.log_temp], lr=0.05)
            for _ in range(100):
                adam.zero_grad()
                loss = criterion(self.forward(logits), labels)
                loss.backward()
                adam.step()
        return self.temperature


class CascadedRouter:
    """Temperature-Calibrated Cascaded Modality Router (CMR) with Abstention support.

    Stage-1 (MiniLM + TextOnlyClassifier) handles high-confidence text cases via early-exit.
    Uncertain (c_t < tau) or missing-text cases escalate to Stage-2 (CLIP + BCIM).
    Escalated predictions with Stage-2 confidence < tau_abstain are flagged for human review.
    """

    def __init__(
        self,
        tau: float = 0.80,
        tau_abstain: float = 0.60,
        t_stage1: float = 1.0,
        t_stage2: float = 1.0,
        calibrated: bool = True,
    ) -> None:
        self.tau = float(tau)
        self.tau_abstain = float(tau_abstain)
        self.t_stage1 = float(t_stage1) if calibrated else 1.0
        self.t_stage2 = float(t_stage2) if calibrated else 1.0
        self.calibrated = bool(calibrated)

    @staticmethod
    def _sigmoid_np(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-x))

    def route_arrays(
        self,
        stage1_logits: np.ndarray,
        stage2_logits: np.ndarray,
        has_text: np.ndarray,
        has_image: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Vectorized routing over a dataset split for fast sweep and stress-test evaluation."""
        stage1_logits = np.asarray(stage1_logits, dtype=np.float64)
        stage2_logits = np.asarray(stage2_logits, dtype=np.float64)
        has_text = np.asarray(has_text, dtype=bool)
        if has_image is None:
            has_image = np.ones_like(has_text, dtype=bool)
        else:
            has_image = np.asarray(has_image, dtype=bool)

        p1 = self._sigmoid_np(stage1_logits / self.t_stage1)
        p2 = self._sigmoid_np(stage2_logits / self.t_stage2)

        c1 = np.maximum(p1, 1.0 - p1)
        c2 = np.maximum(p2, 1.0 - p2)

        # Escalate to Stage-2 if image is available AND (text is missing OR c1 < tau OR tau >= 1.0)
        force_stage2 = self.tau >= 1.0
        escalated = has_image & ((~has_text) | force_stage2 | (c1 < self.tau))

        final_probs = np.where(escalated, p2, p1)
        final_preds = (final_probs >= 0.5).astype(np.int64)
        final_conf = np.maximum(final_probs, 1.0 - final_probs)

        # Abstain / Human-review flag: escalated and Stage-2 confidence < tau_abstain,
        # OR both modalities missing, OR missing image with low Stage-1 confidence
        abstain = (
            (escalated & (c2 < self.tau_abstain))
            | ((~has_text) & (~has_image))
            | ((~has_image) & (c1 < self.tau_abstain))
        )

        return {
            "stage1_probs": p1,
            "stage1_conf": c1,
            "stage2_probs": p2,
            "stage2_conf": c2,
            "escalated": escalated,
            "final_probs": final_probs,
            "final_preds": final_preds,
            "final_conf": final_conf,
            "abstain": abstain,
        }


def build_model(model_name: str, cfg: Dict[str, Any]) -> nn.Module:
    """Factory for all unimodal, baseline, and ablation models."""
    enc_cfg = cfg["encoders"]
    m_cfg = cfg["model"]
    text_dim = int(enc_cfg["text_dim"])
    image_dim = int(enc_cfg["image_dim"])
    proj_dim = int(m_cfg["proj_dim"])
    hidden_dim = int(m_cfg["hidden_dim"])
    dropout = float(m_cfg["dropout"])
    mod_drop = float(m_cfg["modality_dropout_prob"])

    if model_name == "TextOnly":
        return TextOnlyClassifier(text_dim=text_dim, hidden_dim=hidden_dim, dropout=dropout)
    if model_name == "ImageOnly":
        return ImageOnlyClassifier(image_dim=image_dim, hidden_dim=hidden_dim, dropout=dropout)
    if model_name == "NaiveConcat":
        return NaiveConcatFusion(
            text_dim=text_dim,
            image_dim=image_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
    if model_name == "InteractionOnly":
        return InteractionOnlyFusion(
            text_dim=text_dim,
            image_dim=image_dim,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
    if model_name == "BCIM_NoModDrop":
        return BCIMFusion(
            text_dim=text_dim,
            image_dim=image_dim,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            mod_drop_prob=0.0,
        )
    if model_name == "BCIM_Full":
        return BCIMFusion(
            text_dim=text_dim,
            image_dim=image_dim,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            mod_drop_prob=mod_drop,
        )
    raise ValueError(f"Unknown model name: {model_name}")
