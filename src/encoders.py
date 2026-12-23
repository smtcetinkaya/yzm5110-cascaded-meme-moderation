"""Frozen MiniLM + CLIP ViT-B/32 encoder wrappers, embedding caching, and raw-input inference."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm
from transformers import (
    AutoModel,
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPVisionModelWithProjection,
)

from src.data import (
    MemotionDatasetBundle,
    MemotionRecord,
    corrupt_image_blur_dark,
    corrupt_text_ocr,
    make_blank_image,
    make_derangement,
)
from src.utils import count_parameters, ensure_dir, setup_logger


class FrozenMiniLMTextEncoder(nn.Module):
    """Frozen sentence-transformers/all-MiniLM-L6-v2 encoder (384-d mean-pooled L2-normalized)."""

    def __init__(
        self,
        model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_length: int = 128,
        device: Optional[torch.device] = None,
        use_amp: bool = True,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.max_length = max_length
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = bool(use_amp and self.device.type == "cuda")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def _autocast(self):
        if self.use_amp:
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    @torch.inference_mode()
    def encode_batch(self, texts: List[str]) -> torch.Tensor:
        """Encode a batch of raw text strings into L2-normalized float32 embeddings (B, 384)."""
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device, non_blocking=True) for k, v in encoded.items()}
        with self._autocast():
            outputs = self.model(**encoded)
            token_embeddings = outputs.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).type_as(token_embeddings)
            summed = torch.sum(token_embeddings * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = summed / counts
            normed = F.normalize(pooled, p=2, dim=-1)
        return normed.float()

    def param_counts(self) -> Dict[str, int]:
        return count_parameters(self.model)


class FrozenCLIPImageEncoder(nn.Module):
    """Frozen openai/clip-vit-base-patch32 visual encoder (512-d L2-normalized image_embeds)."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        device: Optional[torch.device] = None,
        use_amp: bool = True,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = bool(use_amp and self.device.type == "cuda")

        self.processor = CLIPImageProcessor.from_pretrained(model_id)
        self.model = CLIPVisionModelWithProjection.from_pretrained(model_id).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def _autocast(self):
        if self.use_amp:
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    @torch.inference_mode()
    def encode_batch(self, images: List[Image.Image]) -> torch.Tensor:
        """Encode a batch of RGB PIL images into L2-normalized float32 embeddings (B, 512)."""
        rgb_images = [img.convert("RGB") for img in images]
        inputs = self.processor(images=rgb_images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, non_blocking=True)
        with self._autocast():
            outputs = self.model(pixel_values=pixel_values)
            normed = F.normalize(outputs.image_embeds, p=2, dim=-1)
        return normed.float()

    def param_counts(self) -> Dict[str, int]:
        return count_parameters(self.model)


def _encode_split(
    bundle: MemotionDatasetBundle,
    records: List[MemotionRecord],
    text_encoder: FrozenMiniLMTextEncoder,
    image_encoder: FrozenCLIPImageEncoder,
    batch_size: int,
    split_name: str,
) -> Dict[str, torch.Tensor]:
    """Encode all texts and images in a split and return CPU float32 tensors."""
    n = len(records)
    text_embeds_list: List[torch.Tensor] = []
    image_embeds_list: List[torch.Tensor] = []

    for start in tqdm(
        range(0, n, batch_size),
        desc=f"Encoding {split_name}",
        leave=False,
    ):
        batch_recs = records[start : start + batch_size]
        texts = [r.text for r in batch_recs]
        images = [bundle.get_image(r) for r in batch_recs]

        t_emb = text_encoder.encode_batch(texts).cpu()
        v_emb = image_encoder.encode_batch(images).cpu()
        text_embeds_list.append(t_emb)
        image_embeds_list.append(v_emb)

    return {
        "text_embeds": torch.cat(text_embeds_list, dim=0).float(),
        "image_embeds": torch.cat(image_embeds_list, dim=0).float(),
        "labels": torch.tensor([r.label for r in records], dtype=torch.long),
        "has_text": torch.tensor([r.has_text for r in records], dtype=torch.bool),
        "canonical_indices": torch.tensor(
            [r.canonical_idx for r in records], dtype=torch.long
        ),
    }


def extract_or_load_embeddings(
    bundle: MemotionDatasetBundle,
    text_encoder: FrozenMiniLMTextEncoder,
    image_encoder: FrozenCLIPImageEncoder,
    cfg: Dict[str, Any],
    smoke_test: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Mode 1 (Cached Embedding Mode): extract once and cache to disk for fast multi-seed training."""
    logger = logger or setup_logger()
    cache_dir = ensure_dir(cfg["project"]["cache_dir"])
    cache_path = cache_dir / (
        "embeddings_smoke.pt" if smoke_test else "embeddings.pt"
    )

    expected_signature = {
        "dataset_repo": bundle.metadata["dataset_repo"],
        "total_valid": bundle.metadata["total_valid"],
        "text_model_id": cfg["encoders"]["text_model_id"],
        "image_model_id": cfg["encoders"]["image_model_id"],
        "smoke_test": smoke_test,
        "train_n": len(bundle.train_indices),
        "val_n": len(bundle.val_indices),
        "test_n": len(bundle.test_indices),
    }

    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("signature") == expected_signature:
            logger.info("Loaded cached frozen embeddings from %s", cache_path)
            return cached["splits"]
        logger.info("Embedding cache signature mismatch; regenerating %s", cache_path)

    batch_size = int(cfg["encoders"].get("extract_batch_size", 64))
    logger.info(
        "Extracting frozen MiniLM + CLIP embeddings (batch_size=%d) to %s ...",
        batch_size,
        cache_path,
    )
    splits: Dict[str, Dict[str, torch.Tensor]] = {}
    for split_name in ("train", "val", "test"):
        recs = bundle.get_split_records(split_name)
        splits[split_name] = _encode_split(
            bundle=bundle,
            records=recs,
            text_encoder=text_encoder,
            image_encoder=image_encoder,
            batch_size=batch_size,
            split_name=split_name,
        )

    torch.save({"signature": expected_signature, "splits": splits}, cache_path)
    logger.info("Saved frozen embeddings cache to %s", cache_path)
    return splits


def extract_or_load_corrupted_test_embeddings(
    bundle: MemotionDatasetBundle,
    clean_test: Dict[str, torch.Tensor],
    text_encoder: FrozenMiniLMTextEncoder,
    image_encoder: FrozenCLIPImageEncoder,
    cfg: Dict[str, Any],
    smoke_test: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Dict[str, Any]]:
    """Apply real corruptions to raw test texts & PIL images and re-encode with frozen encoders.

    Corruptions are NEVER approximated by adding Gaussian noise to embeddings.
    """
    logger = logger or setup_logger()
    cache_dir = ensure_dir(cfg["project"]["cache_dir"])
    cache_path = cache_dir / (
        "corrupted_test_embeddings_smoke.pt"
        if smoke_test
        else "corrupted_test_embeddings.pt"
    )

    stress_cfg = cfg["stress_tests"]
    ocr_rates = [float(r) for r in stress_cfg["ocr_noise_rates"]]
    blur_radius = float(stress_cfg["image_blur_radius"])
    brightness_factor = float(stress_cfg["image_brightness_factor"])
    conflict_seed = int(stress_cfg["conflict_seed"])

    expected_signature = {
        "dataset_repo": bundle.metadata["dataset_repo"],
        "test_n": len(bundle.test_indices),
        "ocr_rates": ocr_rates,
        "blur_radius": blur_radius,
        "brightness_factor": brightness_factor,
        "conflict_seed": conflict_seed,
        "smoke_test": smoke_test,
    }

    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("signature") == expected_signature:
            logger.info("Loaded cached raw-corrupted test embeddings from %s", cache_path)
            return cached["conditions"]

    test_recs = bundle.get_split_records("test")
    n_test = len(test_recs)
    batch_size = int(cfg["encoders"].get("extract_batch_size", 64))

    logger.info(
        "Generating realistic raw-input corruptions on %d test samples and re-encoding...",
        n_test,
    )

    conditions: Dict[str, Dict[str, Any]] = {}

    # 1. Clean reference
    conditions["Clean"] = {
        "text_embeds": clean_test["text_embeds"].clone(),
        "image_embeds": clean_test["image_embeds"].clone(),
        "has_text": clean_test["has_text"].clone(),
        "has_image": torch.ones(n_test, dtype=torch.bool),
    }

    # 2. Missing Text (empty string "" re-encoded through MiniLM, has_text=False)
    empty_emb = text_encoder.encode_batch([""]).cpu().repeat(n_test, 1)
    conditions["Missing Text"] = {
        "text_embeds": empty_emb,
        "image_embeds": clean_test["image_embeds"].clone(),
        "has_text": torch.zeros(n_test, dtype=torch.bool),
        "has_image": torch.ones(n_test, dtype=torch.bool),
    }

    # 3. Missing Image (blank unavailable placeholder re-encoded through CLIP, has_image=False)
    blank_emb = image_encoder.encode_batch([make_blank_image()]).cpu().repeat(n_test, 1)
    conditions["Missing Image"] = {
        "text_embeds": clean_test["text_embeds"].clone(),
        "image_embeds": blank_emb,
        "has_text": clean_test["has_text"].clone(),
        "has_image": torch.zeros(n_test, dtype=torch.bool),
    }

    # 4 & 5. OCR Noise 15% & 30% on raw test strings
    for rate in ocr_rates:
        rng = np.random.default_rng(1000 + int(round(rate * 100)))
        noisy_texts = [corrupt_text_ocr(r.text, noise_rate=rate, rng=rng) for r in test_recs]
        t_list: List[torch.Tensor] = []
        for start in tqdm(
            range(0, n_test, batch_size),
            desc=f"Re-encoding OCR Noise {int(rate * 100)}%",
            leave=False,
        ):
            t_list.append(
                text_encoder.encode_batch(noisy_texts[start : start + batch_size]).cpu()
            )
        cond_name = f"OCR Noise {int(round(rate * 100))}%"
        conditions[cond_name] = {
            "text_embeds": torch.cat(t_list, dim=0).float(),
            "image_embeds": clean_test["image_embeds"].clone(),
            "has_text": torch.tensor([len(t.strip()) > 0 for t in noisy_texts], dtype=torch.bool),
            "has_image": torch.ones(n_test, dtype=torch.bool),
        }

    # 6. Corrupted Image (Gaussian Blur + Low Light on raw PIL images)
    v_list: List[torch.Tensor] = []
    for start in tqdm(
        range(0, n_test, batch_size),
        desc="Re-encoding Blur+Dark Images",
        leave=False,
    ):
        batch_recs = test_recs[start : start + batch_size]
        corrupted_imgs = [
            corrupt_image_blur_dark(
                bundle.get_image(r),
                blur_radius=blur_radius,
                brightness_factor=brightness_factor,
            )
            for r in batch_recs
        ]
        v_list.append(image_encoder.encode_batch(corrupted_imgs).cpu())
    conditions["Image Blur+Dark"] = {
        "text_embeds": clean_test["text_embeds"].clone(),
        "image_embeds": torch.cat(v_list, dim=0).float(),
        "has_text": clean_test["has_text"].clone(),
        "has_image": torch.ones(n_test, dtype=torch.bool),
    }

    # 7. Conflicting Inputs (deterministic derangement pairing caption with mismatched image)
    perm = make_derangement(n_test, seed=conflict_seed)
    conditions["Conflicting Inputs"] = {
        "text_embeds": clean_test["text_embeds"].clone(),
        "image_embeds": clean_test["image_embeds"][perm].clone(),
        "has_text": clean_test["has_text"].clone(),
        "has_image": torch.ones(n_test, dtype=torch.bool),
        "mismatch_perm": perm,
    }

    torch.save({"signature": expected_signature, "conditions": conditions}, cache_path)
    logger.info("Saved raw-corrupted test embeddings cache to %s", cache_path)
    return conditions
