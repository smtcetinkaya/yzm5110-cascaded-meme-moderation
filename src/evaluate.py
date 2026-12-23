"""Comprehensive evaluation suite covering all 6 mandatory YZM5110 evaluation criteria."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import psutil
import torch
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.data import MemotionDatasetBundle, MemotionRecord
from src.encoders import FrozenCLIPImageEncoder, FrozenMiniLMTextEncoder
from src.models import BCIMFusion, CascadedRouter
from src.train import ALL_NEURAL_MODELS, predict_logits
from src.utils import (
    aggregate_seed_metrics,
    compute_classification_metrics,
    compute_ece,
    count_parameters,
    ensure_dir,
    format_mean_std,
    get_file_size_mb,
    save_json,
    setup_logger,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _evaluate_trivial_baselines(
    bundle: MemotionDatasetBundle,
    seeds: List[int],
    n_bins: int,
) -> Dict[str, List[Dict[str, float]]]:
    """Evaluate fast classical baselines: MajorityClass and TF-IDF + LogisticRegression."""
    train_recs = bundle.get_split_records("train")
    test_recs = bundle.get_split_records("test")

    y_train = np.array([r.label for r in train_recs], dtype=np.int64)
    y_test = np.array([r.label for r in test_recs], dtype=np.int64)
    train_texts = [r.text for r in train_recs]
    test_texts = [r.text for r in test_recs]

    pos_rate = float(np.mean(y_train == 1))
    maj_probs = np.full(len(y_test), pos_rate, dtype=np.float64)
    maj_metrics = compute_classification_metrics(y_test, maj_probs, n_bins=n_bins)

    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)
    x_train = vec.fit_transform(train_texts)
    x_test = vec.transform(test_texts)

    tfidf_per_seed: List[Dict[str, float]] = []
    for seed in seeds:
        clf = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=seed, C=1.0
        )
        clf.fit(x_train, y_train)
        probs = clf.predict_proba(x_test)[:, 1]
        tfidf_per_seed.append(compute_classification_metrics(y_test, probs, n_bins=n_bins))

    return {
        "MajorityClass": [maj_metrics for _ in seeds],
        "TFIDF_LogReg": tfidf_per_seed,
    }


def _evaluate_cascade_split(
    y_true: np.ndarray,
    stage1_logits: np.ndarray,
    stage2_logits: np.ndarray,
    has_text: np.ndarray,
    has_image: np.ndarray,
    tau: float,
    tau_abstain: float,
    t_stage1: float,
    t_stage2: float,
    calibrated: bool,
    n_bins: int,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Evaluate CascadedRouter on a split and compute classification + routing metrics."""
    router = CascadedRouter(
        tau=tau,
        tau_abstain=tau_abstain,
        t_stage1=t_stage1,
        t_stage2=t_stage2,
        calibrated=calibrated,
    )
    out = router.route_arrays(
        stage1_logits=stage1_logits,
        stage2_logits=stage2_logits,
        has_text=has_text,
        has_image=has_image,
    )
    metrics = compute_classification_metrics(y_true, out["final_probs"], n_bins=n_bins)

    # Early-Exit False Negative Rate (implicit toxicity leakage):
    # Fraction of true offensive samples that exited early at Stage-1 as Not Offensive
    pos_mask = y_true == 1
    early_exit_fn = (~out["escalated"]) & (out["final_preds"] == 0) & pos_mask
    early_exit_fnr = float(np.sum(early_exit_fn) / max(int(np.sum(pos_mask)), 1))

    # Selective Macro-F1 on non-abstained predictions
    keep_mask = ~out["abstain"]
    if int(np.sum(keep_mask)) > 0 and len(np.unique(y_true[keep_mask])) > 1:
        sel_metrics = compute_classification_metrics(
            y_true[keep_mask], out["final_probs"][keep_mask], n_bins=n_bins
        )
        selective_macro_f1 = sel_metrics["macro_f1"]
    else:
        selective_macro_f1 = metrics["macro_f1"]

    metrics.update(
        {
            "escalation_rate": float(np.mean(out["escalated"])),
            "early_exit_rate": float(1.0 - np.mean(out["escalated"])),
            "early_exit_fnr": early_exit_fnr,
            "abstention_rate": float(np.mean(out["abstain"])),
            "selective_macro_f1": float(selective_macro_f1),
            "mean_stage1_conf": float(np.mean(out["stage1_conf"])),
            "mean_stage2_conf": float(np.mean(out["stage2_conf"])),
        }
    )
    return metrics, out


def _profile_raw_latency_and_memory(
    bundle: MemotionDatasetBundle,
    text_encoder: FrozenMiniLMTextEncoder,
    image_encoder: FrozenCLIPImageEncoder,
    seed_models: Dict[str, Dict[str, Any]],
    cfg: Dict[str, Any],
    device: torch.device,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Mode 2: True end-to-end raw-input inference latency & VRAM/RAM benchmark.

    Measures real tokenization + MiniLM + conditional image preprocessing + CLIP + fusion head
    on raw test strings and raw PIL images with GPU warmup and torch.cuda.synchronize().
    """
    bench_cfg = cfg["benchmark"]
    cascade_cfg = cfg["cascade"]
    tau_grid = [float(t) for t in cascade_cfg["tau_grid"]]
    default_tau = float(cascade_cfg["default_tau"])
    batch_eval_size = int(bench_cfg["batch_eval_size"])

    test_recs = bundle.get_split_records("test")
    n_samples = min(int(bench_cfg["num_latency_samples"]), len(test_recs))
    warmup_n = min(int(bench_cfg["warmup_samples"]), n_samples)

    # Pre-load the benchmark subset's raw strings and RGB PIL images into RAM so
    # Arrow disk I/O is excluded while tokenization, CLIP resize/normalize, and neural
    # forward passes are timed end-to-end.
    bench_recs = test_recs[:n_samples]
    raw_texts = [r.text for r in bench_recs]
    raw_has_text = [r.has_text for r in bench_recs]
    raw_images: List[Image.Image] = [bundle.get_image(r) for r in bench_recs]

    text_head = seed_models["TextOnly"]["model"].to(device).eval()
    image_head = seed_models["ImageOnly"]["model"].to(device).eval()
    naive_head = seed_models["NaiveConcat"]["model"].to(device).eval()
    bcim_head = seed_models["BCIM_Full"]["model"].to(device).eval()
    t_stage1 = float(seed_models["TextOnly"]["temperature"])

    logger.info(
        "Running TRUE end-to-end raw-input latency benchmark on %d test samples "
        "(warmup=%d, batch_size=1 & batch_size=%d)...",
        n_samples,
        warmup_n,
        batch_eval_size,
    )

    # Warmup GPU kernels
    with torch.inference_mode():
        for i in range(warmup_n):
            ht = text_encoder.encode_batch([raw_texts[i]])
            hv = image_encoder.encode_batch([raw_images[i]])
            _ = text_head(ht)
            _ = image_head(None, hv)
            _ = naive_head(ht, hv)
            _ = bcim_head(ht, hv)
        _sync_cuda(device)

    def _summarize_times(times_ms: List[float], escalations: Optional[List[bool]] = None) -> Dict[str, float]:
        arr = np.asarray(times_ms, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        summary = {
            "mean_ms": mean_ms,
            "std_ms": float(np.std(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "throughput_sps": float(1000.0 / max(mean_ms, 1e-6)),
        }
        if escalations is not None:
            summary["escalation_rate"] = float(np.mean(escalations))
        return summary

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    bs1_results: Dict[str, Dict[str, float]] = {}

    with torch.inference_mode():
        # 1. TextOnly (bs=1)
        times = []
        for i in range(n_samples):
            _sync_cuda(device)
            t0 = time.perf_counter()
            ht = text_encoder.encode_batch([raw_texts[i]])
            _ = text_head(ht)
            _sync_cuda(device)
            times.append((time.perf_counter() - t0) * 1000.0)
        bs1_results["TextOnly"] = _summarize_times(times, [False] * n_samples)

        # 2. ImageOnly (bs=1)
        times = []
        for i in range(n_samples):
            _sync_cuda(device)
            t0 = time.perf_counter()
            hv = image_encoder.encode_batch([raw_images[i]])
            _ = image_head(None, hv)
            _sync_cuda(device)
            times.append((time.perf_counter() - t0) * 1000.0)
        bs1_results["ImageOnly"] = _summarize_times(times, [True] * n_samples)

        # 3. NaiveConcat (bs=1)
        times = []
        for i in range(n_samples):
            _sync_cuda(device)
            t0 = time.perf_counter()
            ht = text_encoder.encode_batch([raw_texts[i]])
            hv = image_encoder.encode_batch([raw_images[i]])
            _ = naive_head(ht, hv)
            _sync_cuda(device)
            times.append((time.perf_counter() - t0) * 1000.0)
        bs1_results["NaiveConcat"] = _summarize_times(times, [True] * n_samples)

        # 4. BCIM_Full (always multimodal, bs=1)
        times = []
        for i in range(n_samples):
            _sync_cuda(device)
            t0 = time.perf_counter()
            ht = text_encoder.encode_batch([raw_texts[i]])
            hv = image_encoder.encode_batch([raw_images[i]])
            mt = torch.tensor([raw_has_text[i]], dtype=torch.bool, device=device)
            _ = bcim_head(ht, hv, has_text=mt)
            _sync_cuda(device)
            times.append((time.perf_counter() - t0) * 1000.0)
        bs1_results["BCIM_Full"] = _summarize_times(times, [True] * n_samples)

        # 5. Calibrated & Uncalibrated Cascade across full tau grid (true conditional raw-input execution)
        cascade_bs1: Dict[str, Dict[str, Dict[str, float]]] = {
            "calibrated": {},
            "uncalibrated": {},
        }
        for mode_name, temp_val in [("calibrated", t_stage1), ("uncalibrated", 1.0)]:
            for tau in tau_grid:
                times = []
                escs = []
                force_s2 = tau >= 1.0
                for i in range(n_samples):
                    _sync_cuda(device)
                    t0 = time.perf_counter()

                    ht = text_encoder.encode_batch([raw_texts[i]])
                    logit1 = text_head(ht).item()
                    p1 = float(1.0 / (1.0 + np.exp(-np.clip(logit1 / temp_val, -40.0, 40.0))))
                    c1 = max(p1, 1.0 - p1)
                    escalate = (not raw_has_text[i]) or force_s2 or (c1 < tau)
                    if escalate:
                        hv = image_encoder.encode_batch([raw_images[i]])
                        mt = torch.tensor([raw_has_text[i]], dtype=torch.bool, device=device)
                        _ = bcim_head(ht, hv, has_text=mt)

                    _sync_cuda(device)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    escs.append(escalate)

                tau_key = f"{tau:.2f}"
                cascade_bs1[mode_name][tau_key] = _summarize_times(times, escs)

        # 6. Batched throughput (batch_size=32) for TextOnly, BCIM_Full, and CalibratedCascade (default_tau)
        batched_results: Dict[str, Dict[str, float]] = {}

        # Batched TextOnly
        _sync_cuda(device)
        t0 = time.perf_counter()
        for start in range(0, n_samples, batch_eval_size):
            end = min(start + batch_eval_size, n_samples)
            ht = text_encoder.encode_batch(raw_texts[start:end])
            _ = text_head(ht)
        _sync_cuda(device)
        total_ms = (time.perf_counter() - t0) * 1000.0
        batched_results["TextOnly"] = {
            "batch_size": batch_eval_size,
            "mean_ms_per_sample": total_ms / n_samples,
            "throughput_sps": (n_samples * 1000.0) / max(total_ms, 1e-6),
        }

        # Batched BCIM_Full
        _sync_cuda(device)
        t0 = time.perf_counter()
        for start in range(0, n_samples, batch_eval_size):
            end = min(start + batch_eval_size, n_samples)
            ht = text_encoder.encode_batch(raw_texts[start:end])
            hv = image_encoder.encode_batch(raw_images[start:end])
            mt = torch.tensor(raw_has_text[start:end], dtype=torch.bool, device=device)
            _ = bcim_head(ht, hv, has_text=mt)
        _sync_cuda(device)
        total_ms = (time.perf_counter() - t0) * 1000.0
        batched_results["BCIM_Full"] = {
            "batch_size": batch_eval_size,
            "mean_ms_per_sample": total_ms / n_samples,
            "throughput_sps": (n_samples * 1000.0) / max(total_ms, 1e-6),
        }

        # Batched CalibratedCascade at default_tau (CLIP runs ONLY on escalated items in batch)
        _sync_cuda(device)
        t0 = time.perf_counter()
        esc_count = 0
        for start in range(0, n_samples, batch_eval_size):
            end = min(start + batch_eval_size, n_samples)
            ht = text_encoder.encode_batch(raw_texts[start:end])
            logits1 = text_head(ht).cpu().numpy()
            p1 = _sigmoid(logits1 / t_stage1)
            c1 = np.maximum(p1, 1.0 - p1)
            mt_arr = np.array(raw_has_text[start:end], dtype=bool)
            esc_mask = (~mt_arr) | (default_tau >= 1.0) | (c1 < default_tau)
            esc_idxs = np.where(esc_mask)[0]
            esc_count += len(esc_idxs)
            if len(esc_idxs) > 0:
                sub_imgs = [raw_images[start + int(j)] for j in esc_idxs]
                hv_sub = image_encoder.encode_batch(sub_imgs)
                ht_sub = ht[torch.tensor(esc_idxs, dtype=torch.long, device=device)]
                mt_sub = torch.tensor(mt_arr[esc_idxs], dtype=torch.bool, device=device)
                _ = bcim_head(ht_sub, hv_sub, has_text=mt_sub)
        _sync_cuda(device)
        total_ms = (time.perf_counter() - t0) * 1000.0
        batched_results[f"CalibratedCascade_tau{default_tau:.2f}"] = {
            "batch_size": batch_eval_size,
            "mean_ms_per_sample": total_ms / n_samples,
            "throughput_sps": (n_samples * 1000.0) / max(total_ms, 1e-6),
            "escalation_rate": float(esc_count / n_samples),
        }

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0.0
    )
    cpu_ram_mb = float(psutil.Process().memory_info().rss / (1024 * 1024))
    gpu_name = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU-only"
    )

    # Parameter counts & checkpoint sizes
    param_summary = {
        "frozen_minilm": text_encoder.param_counts(),
        "frozen_clip_vision": image_encoder.param_counts(),
        "heads": {
            m: count_parameters(seed_models[m]["model"]) for m in ALL_NEURAL_MODELS
        },
    }
    ckpt_sizes_mb = {
        m: get_file_size_mb(seed_models[m]["ckpt_path"]) for m in ALL_NEURAL_MODELS
    }

    profile = {
        "hardware": {
            "device": str(device),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "peak_gpu_vram_mb": peak_vram_mb,
            "cpu_ram_rss_mb": cpu_ram_mb,
            "num_latency_samples": n_samples,
            "warmup_samples": warmup_n,
        },
        "parameters": param_summary,
        "checkpoint_sizes_mb": ckpt_sizes_mb,
        "batch_size_1_latency": bs1_results,
        "cascade_bs1_latency": cascade_bs1,
        "batched_throughput": batched_results,
    }
    logger.info(
        "Raw-input benchmark complete | GPU=%s | Peak VRAM=%.1f MB | CPU RAM=%.1f MB | "
        "TextOnly=%.2f ms | BCIM=%.2f ms | Cascade(tau=%.2f)=%.2f ms (esc=%.1f%%)",
        gpu_name,
        peak_vram_mb,
        cpu_ram_mb,
        bs1_results["TextOnly"]["mean_ms"],
        bs1_results["BCIM_Full"]["mean_ms"],
        default_tau,
        cascade_bs1["calibrated"][f"{default_tau:.2f}"]["mean_ms"],
        100.0 * cascade_bs1["calibrated"][f"{default_tau:.2f}"]["escalation_rate"],
    )
    return profile


def _export_failure_analysis(
    bundle: MemotionDatasetBundle,
    stage1_logits: np.ndarray,
    stage2_logits: np.ndarray,
    gates: np.ndarray,
    t_stage1: float,
    t_stage2: float,
    tau: float,
    tau_abstain: float,
    top_k: int,
) -> Dict[str, Any]:
    """Export top-K Early-Exit False Negatives and Stage-2 Multimodal Failures."""
    test_recs = bundle.get_split_records("test")
    y_true = np.array([r.label for r in test_recs], dtype=np.int64)
    has_text = np.array([r.has_text for r in test_recs], dtype=bool)
    has_image = np.ones(len(test_recs), dtype=bool)

    router = CascadedRouter(
        tau=tau,
        tau_abstain=tau_abstain,
        t_stage1=t_stage1,
        t_stage2=t_stage2,
        calibrated=True,
    )
    out = router.route_arrays(stage1_logits, stage2_logits, has_text, has_image)
    p1_raw = _sigmoid(stage1_logits)
    mean_g = np.mean(gates, axis=1)

    def _build_record(i: int, failure_type: str) -> Dict[str, Any]:
        rec = test_recs[i]
        return {
            "test_pos": int(i),
            "canonical_idx": int(rec.canonical_idx),
            "hf_row_idx": int(rec.hf_row_idx),
            "caption_text": rec.text,
            "fine_label": rec.fine_label,
            "ground_truth": int(y_true[i]),
            "stage1_prob_raw": float(p1_raw[i]),
            "stage1_prob_cal": float(out["stage1_probs"][i]),
            "stage1_conf_cal": float(out["stage1_conf"][i]),
            "stage2_prob_cal": float(out["stage2_probs"][i]),
            "final_pred": int(out["final_preds"][i]),
            "escalated": bool(out["escalated"][i]),
            "abstain": bool(out["abstain"][i]),
            "mean_gate_g": float(mean_g[i]),
            "failure_type": failure_type,
        }

    # 1. Early-Exit False Negatives (implicit visual/sarcastic toxicity escaping Stage-1)
    ee_fn_indices = [
        i
        for i in range(len(test_recs))
        if (not out["escalated"][i]) and (y_true[i] == 1) and (out["final_preds"][i] == 0)
    ]
    ee_fn_indices.sort(key=lambda i: float(out["stage1_conf"][i]), reverse=True)
    early_exit_fns = [_build_record(i, "early_exit_false_negative") for i in ee_fn_indices[:top_k]]

    # 2. Stage-2 Multimodal Failures (balanced mix of top False Negatives and False Positives)
    s2_fn_indices = [
        i
        for i in range(len(test_recs))
        if out["escalated"][i] and (y_true[i] == 1) and (out["final_preds"][i] == 0)
    ]
    s2_fp_indices = [
        i
        for i in range(len(test_recs))
        if out["escalated"][i] and (y_true[i] == 0) and (out["final_preds"][i] == 1)
    ]
    # Sort by wrong-class confidence descending
    s2_fn_indices.sort(key=lambda i: float(1.0 - out["stage2_probs"][i]), reverse=True)
    s2_fp_indices.sort(key=lambda i: float(out["stage2_probs"][i]), reverse=True)

    n_fn_take = min(len(s2_fn_indices), (top_k + 1) // 2)
    n_fp_take = min(len(s2_fp_indices), top_k - n_fn_take)
    # Fill remaining quota if one side had fewer errors
    if n_fn_take + n_fp_take < top_k:
        if len(s2_fn_indices) > n_fn_take:
            n_fn_take = min(len(s2_fn_indices), top_k - n_fp_take)
        elif len(s2_fp_indices) > n_fp_take:
            n_fp_take = min(len(s2_fp_indices), top_k - n_fn_take)

    stage2_failures = [
        _build_record(i, "stage2_false_negative") for i in s2_fn_indices[:n_fn_take]
    ] + [
        _build_record(i, "stage2_false_positive") for i in s2_fp_indices[:n_fp_take]
    ]

    return {
        "tau": tau,
        "tau_abstain": tau_abstain,
        "counts": {
            "total_test": len(test_recs),
            "total_early_exit": int(np.sum(~out["escalated"])),
            "total_escalated": int(np.sum(out["escalated"])),
            "total_early_exit_fn": len(ee_fn_indices),
            "total_stage2_fn": len(s2_fn_indices),
            "total_stage2_fp": len(s2_fp_indices),
            "total_abstained": int(np.sum(out["abstain"])),
        },
        "early_exit_false_negatives": early_exit_fns,
        "stage2_multimodal_failures": stage2_failures,
    }


def _write_summary_markdown(
    output_dir: Path,
    bundle_meta: Dict[str, Any],
    main_agg: Dict[str, Dict[str, Dict[str, float]]],
    calibration_report: Dict[str, Any],
    threshold_sweep: Dict[str, Any],
    stress_agg: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    resource_profile: Dict[str, Any],
    failure_report: Dict[str, Any],
    default_tau: float,
) -> None:
    """Write a complete, publication-ready Markdown summary of all experimental tables."""
    lines: List[str] = []
    lines.append("# YZM5110 Experimental Results Summary\n")
    lines.append(
        f"- **Dataset:** `{bundle_meta['dataset_repo']}` "
        f"(Valid: {bundle_meta['total_valid']}, Skipped corrupted images: {bundle_meta['skipped_corrupted_images']})\n"
    )
    sp = bundle_meta["split_stats"]
    lines.append(
        f"- **Stratified Split (seed={bundle_meta['seed_split']}):** "
        f"Train={sp['train']['total']} ({sp['train']['offensive_rate']*100:.1f}% off.), "
        f"Val={sp['val']['total']} ({sp['val']['offensive_rate']*100:.1f}% off.), "
        f"Test={sp['test']['total']} ({sp['test']['offensive_rate']*100:.1f}% off.)\n"
    )
    hw = resource_profile["hardware"]
    lines.append(
        f"- **Hardware:** `{hw['gpu_name']}` | PyTorch `{hw['torch_version']}` | "
        f"Peak GPU VRAM: `{hw['peak_gpu_vram_mb']:.1f} MB` | CPU RAM: `{hw['cpu_ram_rss_mb']:.1f} MB`\n\n"
    )

    # Table 1: Main Model Comparison & Ablations
    lines.append("## Table 1: Main Model Comparison & Architecture Ablations (Mean ± Std across Seeds)\n")
    lines.append(
        "| Model | Macro-F1 | Offensive F1 | Offensive Recall | Accuracy | AUROC | ECE ↓ |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
    )
    model_order = [
        "MajorityClass",
        "TFIDF_LogReg",
        "TextOnly",
        "ImageOnly",
        "NaiveConcat",
        "InteractionOnly",
        "BCIM_NoModDrop",
        "BCIM_Full",
        f"UncalibratedCascade (tau={default_tau:.2f})",
        f"CalibratedCascade (tau={default_tau:.2f})",
    ]
    for m in model_order:
        if m not in main_agg:
            continue
        d = main_agg[m]
        lines.append(
            f"| {m} | "
            f"{format_mean_std(d['macro_f1']['mean'], d['macro_f1']['std'])} | "
            f"{format_mean_std(d['offensive_f1']['mean'], d['offensive_f1']['std'])} | "
            f"{format_mean_std(d['offensive_recall']['mean'], d['offensive_recall']['std'])} | "
            f"{format_mean_std(d['accuracy']['mean'], d['accuracy']['std'])} | "
            f"{format_mean_std(d['auroc']['mean'], d['auroc']['std'])} | "
            f"{format_mean_std(d['ece']['mean'], d['ece']['std'])} |\n"
        )
    lines.append("\n")

    # Table 2: Post-hoc Calibration Ablation
    lines.append("## Table 2: Temperature Scaling Calibration Ablation (Test Set)\n")
    lines.append(
        "| Stage | Fitted T | Raw ECE ↓ | Calibrated ECE ↓ | Raw NLL ↓ | Calibrated NLL ↓ | Raw Brier ↓ | Calibrated Brier ↓ |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    for stage_key, label in [("stage1_text", "Stage-1 (MiniLM Text)"), ("stage2_bcim", "Stage-2 (BCIM Full)")]:
        c = calibration_report[stage_key]["aggregated"]
        lines.append(
            f"| {label} | "
            f"{format_mean_std(c['temperature']['mean'], c['temperature']['std'], decimals=3)} | "
            f"{format_mean_std(c['ece_raw']['mean'], c['ece_raw']['std'])} | "
            f"{format_mean_std(c['ece_cal']['mean'], c['ece_cal']['std'])} | "
            f"{format_mean_std(c['nll_raw']['mean'], c['nll_raw']['std'])} | "
            f"{format_mean_std(c['nll_cal']['mean'], c['nll_cal']['std'])} | "
            f"{format_mean_std(c['brier_raw']['mean'], c['brier_raw']['std'])} | "
            f"{format_mean_std(c['brier_cal']['mean'], c['brier_cal']['std'])} |\n"
        )
    lines.append("\n")

    # Table 3: Threshold Sweep (Calibrated Cascade)
    lines.append("## Table 3: Calibrated Cascade Threshold Sweep (Pareto Trade-off)\n")
    lines.append(
        "| τ | Macro-F1 | Off. Recall | Early-Exit FNR ↓ | Visual Escalation (%) | Abstain (%) | Selective Macro-F1 | Raw Latency bs=1 (ms) |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    for tau_str, entry in threshold_sweep["calibrated"].items():
        lat = entry.get("latency_bs1", {})
        lat_str = f"{lat.get('mean_ms', float('nan')):.2f} (p95={lat.get('p95_ms', float('nan')):.2f})"
        lines.append(
            f"| {tau_str} | "
            f"{format_mean_std(entry['macro_f1']['mean'], entry['macro_f1']['std'])} | "
            f"{format_mean_std(entry['offensive_recall']['mean'], entry['offensive_recall']['std'])} | "
            f"{format_mean_std(entry['early_exit_fnr']['mean'], entry['early_exit_fnr']['std'], pct=True)} | "
            f"{format_mean_std(entry['escalation_rate']['mean'], entry['escalation_rate']['std'], pct=True)} | "
            f"{format_mean_std(entry['abstention_rate']['mean'], entry['abstention_rate']['std'], pct=True)} | "
            f"{format_mean_std(entry['selective_macro_f1']['mean'], entry['selective_macro_f1']['std'])} | "
            f"{lat_str} |\n"
        )
    lines.append("\n")

    # Table 4: Stress Tests
    lines.append("## Table 4: Robustness under Missing, Corrupted, and Conflicting Inputs (Macro-F1)\n")
    lines.append(
        "| Condition | NaiveConcat | BCIM_NoModDrop | BCIM_Full | CalibratedCascade | Cascade Escalation (%) | BCIM Mean Gate ḡ |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
    )
    for cond_name, cond_dict in stress_agg.items():
        nc = cond_dict["NaiveConcat"]
        bn = cond_dict["BCIM_NoModDrop"]
        bf = cond_dict["BCIM_Full"]
        cc = cond_dict["CalibratedCascade"]
        lines.append(
            f"| {cond_name} | "
            f"{format_mean_std(nc['macro_f1']['mean'], nc['macro_f1']['std'])} | "
            f"{format_mean_std(bn['macro_f1']['mean'], bn['macro_f1']['std'])} | "
            f"{format_mean_std(bf['macro_f1']['mean'], bf['macro_f1']['std'])} | "
            f"{format_mean_std(cc['macro_f1']['mean'], cc['macro_f1']['std'])} | "
            f"{format_mean_std(cc['escalation_rate']['mean'], cc['escalation_rate']['std'], pct=True)} | "
            f"{format_mean_std(bf['mean_gate_g']['mean'], bf['mean_gate_g']['std'])} |\n"
        )
    lines.append("\n")

    # Table 5: Resource Profile
    lines.append("## Table 5: Quality & Resource Profile (True End-to-End Raw-Input Latency, bs=1)\n")
    lines.append(
        "| System | Trainable Params | Mean Latency (ms) | p50 (ms) | p95 (ms) | Throughput (sps) | Visual Escalation (%) |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
    )
    heads = resource_profile["parameters"]["heads"]
    bs1 = resource_profile["batch_size_1_latency"]
    for sys_name in ["TextOnly", "ImageOnly", "NaiveConcat", "BCIM_Full"]:
        p_cnt = heads[sys_name]["trainable"]
        r = bs1[sys_name]
        lines.append(
            f"| {sys_name} | {p_cnt:,} | {r['mean_ms']:.2f} | {r['p50_ms']:.2f} | "
            f"{r['p95_ms']:.2f} | {r['throughput_sps']:.1f} | {r['escalation_rate']*100:.1f}% |\n"
        )
    tau_key = f"{default_tau:.2f}"
    r_cas = resource_profile["cascade_bs1_latency"]["calibrated"][tau_key]
    cas_params = heads["TextOnly"]["trainable"] + heads["BCIM_Full"]["trainable"]
    lines.append(
        f"| CalibratedCascade (τ={tau_key}) | {cas_params:,} | {r_cas['mean_ms']:.2f} | {r_cas['p50_ms']:.2f} | "
        f"{r_cas['p95_ms']:.2f} | {r_cas['throughput_sps']:.1f} | {r_cas['escalation_rate']*100:.1f}% |\n"
    )
    lines.append(
        f"\n*Frozen encoders:* MiniLM = `{resource_profile['parameters']['frozen_minilm']['total']:,}` params; "
        f"CLIP ViT-B/32 Vision = `{resource_profile['parameters']['frozen_clip_vision']['total']:,}` params.\n\n"
    )

    # Table 6: Failure Analysis Counts
    fc = failure_report["counts"]
    lines.append("## Table 6: Automated Failure Analysis Summary (Seed 42, τ=" + tau_key + ")\n")
    lines.append(
        f"- Total test samples: **{fc['total_test']}** | Early-exited: **{fc['total_early_exit']}** | "
        f"Escalated to Stage-2: **{fc['total_escalated']}** | Flagged Abstain: **{fc['total_abstained']}**\n"
        f"- Early-Exit False Negatives (implicit toxicity leakage): **{fc['total_early_exit_fn']}**\n"
        f"- Stage-2 Multimodal Failures: **{fc['total_stage2_fn']} FN**, **{fc['total_stage2_fp']} FP**\n"
        f"- Detailed top-15 cases exported to `results/failure_cases.json` and `results/failure_cases.csv`.\n"
    )

    summary_path = output_dir / "summary_tables.md"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def run_full_evaluation(
    bundle: MemotionDatasetBundle,
    splits: Dict[str, Dict[str, torch.Tensor]],
    corrupted_conditions: Dict[str, Dict[str, Any]],
    trained: Dict[int, Dict[str, Dict[str, Any]]],
    text_encoder: FrozenMiniLMTextEncoder,
    image_encoder: FrozenCLIPImageEncoder,
    cfg: Dict[str, Any],
    device: torch.device,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Execute all 6 mandatory evaluations and persist JSON/CSV/Markdown artifacts."""
    logger = logger or setup_logger()
    output_dir = ensure_dir(cfg["project"]["output_dir"])
    seeds = sorted(trained.keys())
    primary_seed = seeds[0]
    n_bins = int(cfg["cascade"]["ece_bins"])
    default_tau = float(cfg["cascade"]["default_tau"])
    tau_abstain = float(cfg["cascade"]["tau_abstain"])
    tau_grid = [float(t) for t in cfg["cascade"]["tau_grid"]]

    test_data = splits["test"]
    y_test = test_data["labels"].numpy()
    has_text_test = test_data["has_text"].numpy().astype(bool)
    has_image_test = np.ones_like(has_text_test, dtype=bool)

    # ------------------------------------------------------------------
    # 1. Main Model Comparison & Ablations (All Seeds)
    # ------------------------------------------------------------------
    logger.info("Running Evaluation 1 & 2 & 3a: Baselines, Unimodal & Architecture Ablations...")
    per_seed_main: Dict[str, List[Dict[str, float]]] = _evaluate_trivial_baselines(
        bundle, seeds, n_bins=n_bins
    )
    for m in ALL_NEURAL_MODELS:
        per_seed_main[m] = []
    uncal_key = f"UncalibratedCascade (tau={default_tau:.2f})"
    cal_key = f"CalibratedCascade (tau={default_tau:.2f})"
    per_seed_main[uncal_key] = []
    per_seed_main[cal_key] = []

    # Cache test logits per seed for reuse in calibration, sweep, and failure analysis
    test_logits_by_seed: Dict[int, Dict[str, np.ndarray]] = {}
    bcim_clean_gates_primary: Optional[np.ndarray] = None

    for seed in seeds:
        test_logits_by_seed[seed] = {}
        for m in ALL_NEURAL_MODELS:
            model = trained[seed][m]["model"]
            need_gate = (seed == primary_seed) and (m == "BCIM_Full")
            logits, gates = predict_logits(
                model,
                test_data["text_embeds"],
                test_data["image_embeds"],
                has_text=test_data["has_text"],
                device=device,
                return_gate=need_gate,
            )
            test_logits_by_seed[seed][m] = logits
            if need_gate:
                bcim_clean_gates_primary = gates

            temp = float(trained[seed][m]["temperature"])
            probs = _sigmoid(logits / temp) if m == "BCIM_Full" else _sigmoid(logits)
            metrics = compute_classification_metrics(y_test, probs, n_bins=n_bins)
            per_seed_main[m].append(metrics)

        # Cascade at default_tau (uncalibrated vs calibrated)
        s1_logits = test_logits_by_seed[seed]["TextOnly"]
        s2_logits = test_logits_by_seed[seed]["BCIM_Full"]
        t1 = float(trained[seed]["TextOnly"]["temperature"])
        t2 = float(trained[seed]["BCIM_Full"]["temperature"])

        m_uncal, _ = _evaluate_cascade_split(
            y_test, s1_logits, s2_logits, has_text_test, has_image_test,
            tau=default_tau, tau_abstain=tau_abstain, t_stage1=t1, t_stage2=t2,
            calibrated=False, n_bins=n_bins,
        )
        m_cal, _ = _evaluate_cascade_split(
            y_test, s1_logits, s2_logits, has_text_test, has_image_test,
            tau=default_tau, tau_abstain=tau_abstain, t_stage1=t1, t_stage2=t2,
            calibrated=True, n_bins=n_bins,
        )
        per_seed_main[uncal_key].append(m_uncal)
        per_seed_main[cal_key].append(m_cal)

    main_agg = {m: aggregate_seed_metrics(vals) for m, vals in per_seed_main.items()}
    save_json(
        {"seeds": seeds, "per_seed": per_seed_main, "aggregated": main_agg},
        output_dir / "main_metrics.json",
    )

    main_rows = []
    for m, d in main_agg.items():
        row = {"model": m}
        for k in ["macro_f1", "offensive_f1", "offensive_recall", "accuracy", "auroc", "ece", "nll", "brier_score"]:
            if k in d:
                row[f"{k}_mean"] = d[k]["mean"]
                row[f"{k}_std"] = d[k]["std"]
        main_rows.append(row)
    pd.DataFrame(main_rows).to_csv(output_dir / "main_metrics.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Calibration Ablation (Stage-1 & Stage-2 Before vs. After Temperature Scaling)
    # ------------------------------------------------------------------
    logger.info("Running Evaluation 3b: Temperature Scaling Calibration Ablation...")
    cal_report: Dict[str, Any] = {}
    for stage_key, model_name in [("stage1_text", "TextOnly"), ("stage2_bcim", "BCIM_Full")]:
        seed_cal_list: List[Dict[str, float]] = []
        primary_rel_raw: Dict[str, Any] = {}
        primary_rel_cal: Dict[str, Any] = {}
        primary_conf_raw: List[float] = []
        primary_conf_cal: List[float] = []

        for seed in seeds:
            logits = test_logits_by_seed[seed][model_name]
            temp = float(trained[seed][model_name]["temperature"])
            p_raw = _sigmoid(logits)
            p_cal = _sigmoid(logits / temp)

            m_raw = compute_classification_metrics(y_test, p_raw, n_bins=n_bins)
            m_cal = compute_classification_metrics(y_test, p_cal, n_bins=n_bins)
            ece_raw, rel_raw = compute_ece(y_test, p_raw, n_bins=n_bins)
            ece_cal, rel_cal = compute_ece(y_test, p_cal, n_bins=n_bins)

            seed_cal_list.append(
                {
                    "temperature": temp,
                    "ece_raw": ece_raw,
                    "ece_cal": ece_cal,
                    "nll_raw": m_raw["nll"],
                    "nll_cal": m_cal["nll"],
                    "brier_raw": m_raw["brier_score"],
                    "brier_cal": m_cal["brier_score"],
                    "macro_f1_raw": m_raw["macro_f1"],
                    "macro_f1_cal": m_cal["macro_f1"],
                }
            )
            if seed == primary_seed:
                primary_rel_raw = rel_raw
                primary_rel_cal = rel_cal
                primary_conf_raw = np.maximum(p_raw, 1.0 - p_raw).tolist()
                primary_conf_cal = np.maximum(p_cal, 1.0 - p_cal).tolist()

        cal_report[stage_key] = {
            "per_seed": seed_cal_list,
            "aggregated": aggregate_seed_metrics(seed_cal_list),
            "primary_seed": primary_seed,
            "reliability_raw": primary_rel_raw,
            "reliability_cal": primary_rel_cal,
            "confidences_raw": primary_conf_raw,
            "confidences_cal": primary_conf_cal,
        }
    save_json(cal_report, output_dir / "calibration_ablation.json")

    # ------------------------------------------------------------------
    # 3. Resource & True End-to-End Raw-Input Latency Profiler (Run before sweep merge)
    # ------------------------------------------------------------------
    logger.info("Running Evaluation 5: True End-to-End Raw-Input Latency & Memory Profiler...")
    resource_profile = _profile_raw_latency_and_memory(
        bundle=bundle,
        text_encoder=text_encoder,
        image_encoder=image_encoder,
        seed_models=trained[primary_seed],
        cfg=cfg,
        device=device,
        logger=logger,
    )
    save_json(resource_profile, output_dir / "resource_profile.json")

    # ------------------------------------------------------------------
    # 4. Threshold Sweep (Uncalibrated vs. Calibrated + Merged True Raw Latency)
    # ------------------------------------------------------------------
    logger.info("Running Evaluation 3c: Cascade Threshold Sweep across %d thresholds...", len(tau_grid))
    threshold_sweep: Dict[str, Dict[str, Any]] = {"calibrated": {}, "uncalibrated": {}}
    sweep_rows: List[Dict[str, Any]] = []

    for mode_name, is_cal in [("calibrated", True), ("uncalibrated", False)]:
        for tau in tau_grid:
            tau_key = f"{tau:.2f}"
            per_seed_tau: List[Dict[str, float]] = []
            for seed in seeds:
                m_tau, _ = _evaluate_cascade_split(
                    y_test,
                    test_logits_by_seed[seed]["TextOnly"],
                    test_logits_by_seed[seed]["BCIM_Full"],
                    has_text_test,
                    has_image_test,
                    tau=tau,
                    tau_abstain=tau_abstain,
                    t_stage1=float(trained[seed]["TextOnly"]["temperature"]),
                    t_stage2=float(trained[seed]["BCIM_Full"]["temperature"]),
                    calibrated=is_cal,
                    n_bins=n_bins,
                )
                per_seed_tau.append(m_tau)
            agg_tau = aggregate_seed_metrics(per_seed_tau)
            lat_info = resource_profile["cascade_bs1_latency"][mode_name][tau_key]
            agg_tau["latency_bs1"] = lat_info
            threshold_sweep[mode_name][tau_key] = agg_tau

            sweep_rows.append(
                {
                    "mode": mode_name,
                    "tau": tau,
                    "macro_f1_mean": agg_tau["macro_f1"]["mean"],
                    "macro_f1_std": agg_tau["macro_f1"]["std"],
                    "offensive_recall_mean": agg_tau["offensive_recall"]["mean"],
                    "offensive_recall_std": agg_tau["offensive_recall"]["std"],
                    "early_exit_fnr_mean": agg_tau["early_exit_fnr"]["mean"],
                    "early_exit_fnr_std": agg_tau["early_exit_fnr"]["std"],
                    "escalation_rate_mean": agg_tau["escalation_rate"]["mean"],
                    "escalation_rate_std": agg_tau["escalation_rate"]["std"],
                    "abstention_rate_mean": agg_tau["abstention_rate"]["mean"],
                    "selective_macro_f1_mean": agg_tau["selective_macro_f1"]["mean"],
                    "latency_mean_ms": lat_info["mean_ms"],
                    "latency_p50_ms": lat_info["p50_ms"],
                    "latency_p95_ms": lat_info["p95_ms"],
                }
            )

    save_json(threshold_sweep, output_dir / "threshold_sweep.json")
    pd.DataFrame(sweep_rows).to_csv(output_dir / "threshold_sweep.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Missing, Corrupted, and Conflicting Input Stress Tests
    # ------------------------------------------------------------------
    logger.info("Running Evaluation 4: Missing, Corrupted, and Conflicting Input Stress Tests...")
    stress_models = ["TextOnly", "ImageOnly", "NaiveConcat", "BCIM_NoModDrop", "BCIM_Full"]
    stress_per_seed: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
    stress_agg: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    gate_distributions: Dict[str, List[float]] = {}
    stress_rows: List[Dict[str, Any]] = []

    for cond_name, cond_data in corrupted_conditions.items():
        ht = cond_data["text_embeds"]
        hv = cond_data["image_embeds"]
        mt = cond_data["has_text"]
        mv = cond_data["has_image"]
        mt_np = mt.numpy().astype(bool)
        mv_np = mv.numpy().astype(bool)

        stress_per_seed[cond_name] = {m: [] for m in stress_models + ["CalibratedCascade"]}

        for seed in seeds:
            cond_logits: Dict[str, np.ndarray] = {}
            for m in stress_models:
                model = trained[seed][m]["model"]
                is_bcim = isinstance(model, BCIMFusion)
                # NaiveConcat receives raw embeddings without missing-modality awareness;
                # BCIM models receive explicit presence masks consistent with modality-dropout design.
                logits, gates = predict_logits(
                    model,
                    ht,
                    hv,
                    has_text=mt if is_bcim else None,
                    has_image=mv if is_bcim else None,
                    device=device,
                    return_gate=is_bcim,
                )
                cond_logits[m] = logits
                temp = float(trained[seed][m]["temperature"])
                probs = _sigmoid(logits / temp) if m == "BCIM_Full" else _sigmoid(logits)
                metrics = compute_classification_metrics(y_test, probs, n_bins=n_bins)

                if gates is not None:
                    sample_mean_g = np.mean(gates, axis=1)
                    metrics["mean_gate_g"] = float(np.mean(sample_mean_g))
                    metrics["std_gate_g"] = float(np.std(sample_mean_g))
                    if seed == primary_seed and m == "BCIM_Full":
                        gate_distributions[cond_name] = sample_mean_g.tolist()
                else:
                    metrics["mean_gate_g"] = float("nan")
                    metrics["std_gate_g"] = float("nan")

                stress_per_seed[cond_name][m].append(metrics)

            # CalibratedCascade under stress condition
            m_cas, _ = _evaluate_cascade_split(
                y_test,
                cond_logits["TextOnly"],
                cond_logits["BCIM_Full"],
                has_text=mt_np,
                has_image=mv_np,
                tau=default_tau,
                tau_abstain=tau_abstain,
                t_stage1=float(trained[seed]["TextOnly"]["temperature"]),
                t_stage2=float(trained[seed]["BCIM_Full"]["temperature"]),
                calibrated=True,
                n_bins=n_bins,
            )
            stress_per_seed[cond_name]["CalibratedCascade"].append(m_cas)

        stress_agg[cond_name] = {
            m: aggregate_seed_metrics(vals) for m, vals in stress_per_seed[cond_name].items()
        }
        for m, agg_m in stress_agg[cond_name].items():
            row = {
                "condition": cond_name,
                "model": m,
                "macro_f1_mean": agg_m["macro_f1"]["mean"],
                "macro_f1_std": agg_m["macro_f1"]["std"],
                "offensive_recall_mean": agg_m["offensive_recall"]["mean"],
                "auroc_mean": agg_m["auroc"]["mean"],
                "escalation_rate_mean": agg_m["escalation_rate"]["mean"] if "escalation_rate" in agg_m else float("nan"),
                "abstention_rate_mean": agg_m["abstention_rate"]["mean"] if "abstention_rate" in agg_m else float("nan"),
                "mean_gate_g_mean": agg_m["mean_gate_g"]["mean"] if "mean_gate_g" in agg_m else float("nan"),
            }
            stress_rows.append(row)

    save_json(
        {"seeds": seeds, "default_tau": default_tau, "per_seed": stress_per_seed, "aggregated": stress_agg},
        output_dir / "stress_tests.json",
    )
    pd.DataFrame(stress_rows).to_csv(output_dir / "stress_tests.csv", index=False)
    save_json(
        {"primary_seed": primary_seed, "distributions": gate_distributions},
        output_dir / "gate_distributions.json",
    )

    # ------------------------------------------------------------------
    # 6. Automated Failure Analysis Export
    # ------------------------------------------------------------------
    logger.info("Running Evaluation 6: Exporting Failure Analysis Cases...")
    assert bcim_clean_gates_primary is not None
    failure_report = _export_failure_analysis(
        bundle=bundle,
        stage1_logits=test_logits_by_seed[primary_seed]["TextOnly"],
        stage2_logits=test_logits_by_seed[primary_seed]["BCIM_Full"],
        gates=bcim_clean_gates_primary,
        t_stage1=float(trained[primary_seed]["TextOnly"]["temperature"]),
        t_stage2=float(trained[primary_seed]["BCIM_Full"]["temperature"]),
        tau=default_tau,
        tau_abstain=tau_abstain,
        top_k=int(cfg["benchmark"]["top_k_failures"]),
    )
    save_json(failure_report, output_dir / "failure_cases.json")

    failure_rows = (
        failure_report["early_exit_false_negatives"]
        + failure_report["stage2_multimodal_failures"]
    )
    pd.DataFrame(failure_rows).to_csv(output_dir / "failure_cases.csv", index=False)

    # ------------------------------------------------------------------
    # Write Consolidated Markdown Summary Tables
    # ------------------------------------------------------------------
    _write_summary_markdown(
        output_dir=output_dir,
        bundle_meta=bundle.metadata,
        main_agg=main_agg,
        calibration_report=cal_report,
        threshold_sweep=threshold_sweep,
        stress_agg=stress_agg,
        resource_profile=resource_profile,
        failure_report=failure_report,
        default_tau=default_tau,
    )
    logger.info("All 6 evaluations completed! Summary saved to %s", output_dir / "summary_tables.md")

    return {
        "main_metrics": main_agg,
        "calibration": cal_report,
        "threshold_sweep": threshold_sweep,
        "stress_tests": stress_agg,
        "resource_profile": resource_profile,
        "failure_cases": failure_report,
    }
