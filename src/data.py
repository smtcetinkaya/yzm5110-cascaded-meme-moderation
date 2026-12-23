"""Hugging Face Memotion 7k loader, schema validator, deterministic splitter, and raw corruptions."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from src.utils import load_json, save_json, setup_logger

# Canonical binary label mapping for Memotion 7k offensiveness task
NOT_OFFENSIVE_LABELS = {"not_offensive", "notoffensive", "0", "non_offensive"}
OFFENSIVE_LABELS = {
    "slight",
    "slightly_offensive",
    "very_offensive",
    "hateful_offensive",
    "highly_offensive",
    "offensive",
    "1",
}

# Realistic OCR character-level confusion table
OCR_CONFUSION_MAP: Dict[str, str] = {
    "o": "0",
    "O": "0",
    "0": "O",
    "l": "1",
    "I": "1",
    "1": "l",
    "i": "l",
    "e": "c",
    "E": "F",
    "s": "5",
    "S": "5",
    "a": "@",
    "A": "4",
    "B": "8",
    "g": "9",
    "m": "rn",
    "n": "m",
    "t": "f",
    "u": "v",
    "w": "vv",
    "c": "e",
}


@dataclass
class MemotionRecord:
    """Lightweight metadata record for a validated Memotion sample."""

    canonical_idx: int
    hf_row_idx: int
    text: str
    text_ocr: str
    has_text: bool
    label: int
    fine_label: str


class MemotionDatasetBundle:
    """Arrow-backed Memotion dataset with deterministic train/val/test splits."""

    def __init__(
        self,
        hf_dataset: Dataset,
        image_col: str,
        records: List[MemotionRecord],
        train_indices: List[int],
        val_indices: List[int],
        test_indices: List[int],
        metadata: Dict[str, Any],
    ) -> None:
        self.hf_dataset = hf_dataset
        self.image_col = image_col
        self.records = records
        self.train_indices = train_indices
        self.val_indices = val_indices
        self.test_indices = test_indices
        self.metadata = metadata

    def get_split_records(self, split: str) -> List[MemotionRecord]:
        if split == "train":
            idxs = self.train_indices
        elif split == "val":
            idxs = self.val_indices
        elif split == "test":
            idxs = self.test_indices
        else:
            raise ValueError(f"Unknown split: {split}")
        return [self.records[i] for i in idxs]

    def get_image(self, record: MemotionRecord) -> Image.Image:
        """Lazily decode and return RGB PIL image for a validated record."""
        raw_img = self.hf_dataset[record.hf_row_idx][self.image_col]
        if isinstance(raw_img, list):
            raw_img = raw_img[0]
        if not isinstance(raw_img, Image.Image):
            raise ValueError(f"Expected PIL.Image, got {type(raw_img)}")
        return raw_img.convert("RGB")


def _normalize_label(raw_label: Any) -> Optional[Tuple[int, str]]:
    """Map Memotion offensiveness label string to binary (0/1) and canonical fine label."""
    if raw_label is None:
        return None
    norm = str(raw_label).strip().lower().replace("-", "_").replace(" ", "_")
    if norm in NOT_OFFENSIVE_LABELS:
        return 0, "not_offensive"
    if norm in OFFENSIVE_LABELS:
        return 1, norm
    return None


def _clean_text(val: Any) -> str:
    """Clean OCR/corrected text field; return empty string for missing/NaN values."""
    if val is None:
        return ""
    s = str(val).strip()
    if s.lower() in {"", "nan", "none", "null"}:
        return ""
    return s


def _resolve_schema(columns: List[str]) -> Tuple[str, str, Optional[str], str]:
    """Dynamically identify image, primary text, secondary OCR text, and label columns."""
    col_set = set(columns)

    # Image column
    image_col = None
    for cand in ("image", "images", "img"):
        if cand in col_set:
            image_col = cand
            break
    if image_col is None:
        raise ValueError(f"Could not locate image column in dataset columns: {columns}")

    # Text columns (prefer text_corrected, fallback to text_ocr or text)
    primary_text_col = None
    ocr_text_col = None
    if "text_corrected" in col_set:
        primary_text_col = "text_corrected"
        ocr_text_col = "text_ocr" if "text_ocr" in col_set else None
    elif "text_ocr" in col_set:
        primary_text_col = "text_ocr"
        ocr_text_col = "text_ocr"
    elif "text" in col_set:
        primary_text_col = "text"
    else:
        raise ValueError(f"Could not locate text column in dataset columns: {columns}")

    # Label column
    label_col = None
    for cand in ("offensive", "label", "offensiveness"):
        if cand in col_set:
            label_col = cand
            break
    if label_col is None:
        raise ValueError(f"Could not locate offensive label column in dataset columns: {columns}")

    return image_col, primary_text_col, ocr_text_col, label_col


def _load_hf_memotion(
    cfg: Dict[str, Any], logger: logging.Logger
) -> Tuple[Dataset, str, Optional[str]]:
    """Load public Memotion 7k dataset from Hugging Face with automatic fallbacks."""
    ds_cfg = cfg["dataset"]
    candidates: List[Tuple[str, Optional[str]]] = [
        (ds_cfg["primary_repo"], ds_cfg.get("primary_config"))
    ]
    for fb in ds_cfg.get("fallback_repos", []):
        candidates.append((fb["repo"], fb.get("config")))

    last_error: Optional[Exception] = None
    for repo_id, subset_cfg in candidates:
        try:
            logger.info(
                "Attempting to load Memotion dataset from Hugging Face: %s (config=%s)",
                repo_id,
                subset_cfg,
            )
            loaded = (
                load_dataset(repo_id, subset_cfg)
                if subset_cfg
                else load_dataset(repo_id)
            )
            if isinstance(loaded, DatasetDict):
                split_names = sorted(loaded.keys())
                # Keep common columns across splits
                common_cols = list(loaded[split_names[0]].column_names)
                datasets_to_concat = [
                    loaded[s].select_columns(common_cols) for s in split_names
                ]
                combined = concatenate_datasets(datasets_to_concat)
            else:
                combined = loaded
            logger.info(
                "Successfully loaded %s with %d total rows and columns: %s",
                repo_id,
                len(combined),
                combined.column_names,
            )
            return combined, repo_id, subset_cfg
        except Exception as exc:
            logger.warning("Failed to load %s (%s): %s", repo_id, subset_cfg, exc)
            last_error = exc

    raise RuntimeError(
        f"Unable to load any public Hugging Face Memotion dataset. Last error: {last_error}"
    )


def _validate_single_image(hf_ds: Dataset, idx: int, image_col: str) -> bool:
    """Verify an image can be decoded and converted to non-empty RGB."""
    try:
        raw_img = hf_ds[idx][image_col]
        if isinstance(raw_img, list):
            if not raw_img:
                return False
            raw_img = raw_img[0]
        if not isinstance(raw_img, Image.Image):
            return False
        rgb = raw_img.convert("RGB")
        rgb.load()
        w, h = rgb.size
        return w > 0 and h > 0
    except Exception:
        return False


def load_memotion_bundle(
    cfg: Dict[str, Any],
    smoke_test: bool = False,
    logger: Optional[logging.Logger] = None,
) -> MemotionDatasetBundle:
    """Load, validate, and deterministically split Memotion 7k (70/15/15 stratified)."""
    logger = logger or setup_logger()
    hf_ds, repo_id, subset_cfg = _load_hf_memotion(cfg, logger)
    image_col, primary_text_col, ocr_text_col, label_col = _resolve_schema(
        hf_ds.column_names
    )
    logger.info(
        "Resolved schema -> image='%s', text='%s', ocr='%s', label='%s'",
        image_col,
        primary_text_col,
        ocr_text_col,
        label_col,
    )

    # Extract lightweight metadata columns without decoding images first
    meta_cols = [c for c in {primary_text_col, ocr_text_col, label_col} if c is not None]
    meta_ds = hf_ds.select_columns(meta_cols)

    preliminary: List[Tuple[int, str, str, bool, int, str]] = []
    skipped_bad_label = 0
    for hf_idx in range(len(meta_ds)):
        row = meta_ds[hf_idx]
        parsed_label = _normalize_label(row[label_col])
        if parsed_label is None:
            skipped_bad_label += 1
            continue
        bin_label, fine_label = parsed_label

        primary_txt = _clean_text(row[primary_text_col])
        ocr_txt = _clean_text(row[ocr_text_col]) if ocr_text_col else primary_txt
        final_txt = primary_txt if primary_txt else ocr_txt
        has_text = len(final_txt) > 0
        preliminary.append((hf_idx, final_txt, ocr_txt, has_text, bin_label, fine_label))

    # In smoke_test mode, stratified-subsample candidate rows first for <60s turnaround
    if smoke_test:
        target_n = int(cfg["dataset"].get("smoke_test_samples", 200))
        cand_n = min(len(preliminary), target_n + 40)
        if cand_n < len(preliminary):
            all_y = np.array([p[4] for p in preliminary])
            cand_indices, _ = train_test_split(
                np.arange(len(preliminary)),
                train_size=cand_n,
                stratify=all_y,
                random_state=int(cfg["project"]["seed_split"]),
            )
            cand_indices = sorted(int(i) for i in cand_indices)
            preliminary = [preliminary[i] for i in cand_indices]

    # Validate image readability (streaming without retaining PIL objects in RAM)
    records: List[MemotionRecord] = []
    skipped_corrupted_images = 0
    fine_counts: Dict[str, int] = {}
    missing_text_count = 0

    for hf_idx, final_txt, ocr_txt, has_text, bin_label, fine_label in tqdm(
        preliminary, desc="Validating Memotion images", leave=False
    ):
        if not _validate_single_image(hf_ds, hf_idx, image_col):
            skipped_corrupted_images += 1
            continue
        rec = MemotionRecord(
            canonical_idx=len(records),
            hf_row_idx=hf_idx,
            text=final_txt,
            text_ocr=ocr_txt,
            has_text=has_text,
            label=bin_label,
            fine_label=fine_label,
        )
        records.append(rec)
        fine_counts[fine_label] = fine_counts.get(fine_label, 0) + 1
        if not has_text:
            missing_text_count += 1

    if smoke_test:
        target_n = int(cfg["dataset"].get("smoke_test_samples", 200))
        if len(records) > target_n:
            y_all = np.array([r.label for r in records])
            keep_idx, _ = train_test_split(
                np.arange(len(records)),
                train_size=target_n,
                stratify=y_all,
                random_state=int(cfg["project"]["seed_split"]),
            )
            keep_idx = sorted(int(i) for i in keep_idx)
            records = [
                MemotionRecord(
                    canonical_idx=new_i,
                    hf_row_idx=records[old_i].hf_row_idx,
                    text=records[old_i].text,
                    text_ocr=records[old_i].text_ocr,
                    has_text=records[old_i].has_text,
                    label=records[old_i].label,
                    fine_label=records[old_i].fine_label,
                )
                for new_i, old_i in enumerate(keep_idx)
            ]

    n_valid = len(records)
    labels = np.array([r.label for r in records], dtype=np.int64)
    all_indices = np.arange(n_valid)

    output_dir = Path(cfg["project"]["output_dir"])
    split_file = output_dir / (
        "split_indices_smoke.json" if smoke_test else "split_indices.json"
    )

    reuse_split = False
    if split_file.exists():
        saved = load_json(split_file)
        if (
            saved.get("dataset_repo") == repo_id
            and saved.get("total_valid") == n_valid
            and saved.get("smoke_test") == smoke_test
        ):
            train_idx = [int(i) for i in saved["train_indices"]]
            val_idx = [int(i) for i in saved["val_indices"]]
            test_idx = [int(i) for i in saved["test_indices"]]
            reuse_split = True
            logger.info("Loaded deterministic split indices from %s", split_file)

    if not reuse_split:
        seed_split = int(cfg["project"]["seed_split"])
        train_ratio = float(cfg["dataset"]["train_ratio"])
        val_ratio = float(cfg["dataset"]["val_ratio"])
        test_ratio = float(cfg["dataset"]["test_ratio"])
        temp_ratio = val_ratio + test_ratio
        test_share_of_temp = test_ratio / temp_ratio

        train_arr, temp_arr = train_test_split(
            all_indices,
            test_size=temp_ratio,
            stratify=labels,
            random_state=seed_split,
        )
        val_arr, test_arr = train_test_split(
            temp_arr,
            test_size=test_share_of_temp,
            stratify=labels[temp_arr],
            random_state=seed_split,
        )
        train_idx = sorted(int(i) for i in train_arr)
        val_idx = sorted(int(i) for i in val_arr)
        test_idx = sorted(int(i) for i in test_arr)

    binary_counts = {
        "not_offensive_0": int(np.sum(labels == 0)),
        "offensive_1": int(np.sum(labels == 1)),
    }
    split_stats = {
        split_name: {
            "total": len(idxs),
            "not_offensive_0": int(np.sum(labels[idxs] == 0)),
            "offensive_1": int(np.sum(labels[idxs] == 1)),
            "offensive_rate": float(np.mean(labels[idxs] == 1)),
        }
        for split_name, idxs in [
            ("train", train_idx),
            ("val", val_idx),
            ("test", test_idx),
        ]
    }

    metadata = {
        "dataset_repo": repo_id,
        "dataset_config": subset_cfg,
        "smoke_test": smoke_test,
        "total_raw_rows": len(hf_ds),
        "total_valid": n_valid,
        "skipped_corrupted_images": skipped_corrupted_images,
        "skipped_invalid_labels": skipped_bad_label,
        "missing_text_count": missing_text_count,
        "fine_label_counts": fine_counts,
        "binary_label_counts": binary_counts,
        "split_stats": split_stats,
        "seed_split": int(cfg["project"]["seed_split"]),
        "train_indices": train_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
    }
    save_json(metadata, split_file)

    logger.info(
        "Dataset ready: %d valid (skipped %d corrupted images, %d bad labels, %d empty texts). "
        "Split sizes -> train=%d, val=%d, test=%d (offensive rate=%.2f%%)",
        n_valid,
        skipped_corrupted_images,
        skipped_bad_label,
        missing_text_count,
        len(train_idx),
        len(val_idx),
        len(test_idx),
        100.0 * float(np.mean(labels == 1)),
    )

    return MemotionDatasetBundle(
        hf_dataset=hf_ds,
        image_col=image_col,
        records=records,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Realistic Raw-Input Corruption Transforms (for Stress Tests & Live Demo)
# ---------------------------------------------------------------------------


def corrupt_text_ocr(
    text: str,
    noise_rate: float = 0.15,
    rng: Optional[np.random.Generator] = None,
) -> str:
    """Apply realistic OCR character substitutions, deletions, and adjacent swaps."""
    if not text or noise_rate <= 0.0:
        return text
    if rng is None:
        rng = np.random.default_rng(42)

    chars = list(text)
    out: List[str] = []
    i = 0
    n = len(chars)
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"

    while i < n:
        ch = chars[i]
        if ch.isspace() or rng.random() >= noise_rate:
            out.append(ch)
            i += 1
            continue

        op = rng.random()
        if op < 0.55:
            # OCR glyph confusion substitution
            if ch in OCR_CONFUSION_MAP:
                out.append(OCR_CONFUSION_MAP[ch])
            else:
                out.append(alphabet[int(rng.integers(0, len(alphabet)))])
            i += 1
        elif op < 0.80:
            # Character deletion (dropped OCR glyph)
            i += 1
        else:
            # Adjacent character transposition / swap
            if i + 1 < n and not chars[i + 1].isspace():
                out.append(chars[i + 1])
                out.append(ch)
                i += 2
            else:
                out.append(ch)
                i += 1

    return "".join(out)


def corrupt_image_blur_dark(
    image: Image.Image,
    blur_radius: float = 3.5,
    brightness_factor: float = 0.35,
) -> Image.Image:
    """Apply realistic visual degradation: Gaussian blur + low-light darkening."""
    rgb = image.convert("RGB")
    blurred = rgb.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    darkened = ImageEnhance.Brightness(blurred).enhance(brightness_factor)
    return darkened


def make_blank_image(size: Tuple[int, int] = (224, 224)) -> Image.Image:
    """Return a black unavailable/missing image placeholder."""
    return Image.new("RGB", size, color=(0, 0, 0))


def make_derangement(n: int, seed: int = 42) -> np.ndarray:
    """Generate a deterministic permutation with no fixed points (perm[i] != i)."""
    if n < 2:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    # Fix any accidental fixed points deterministically via cyclic swap
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    return perm.astype(np.int64)
