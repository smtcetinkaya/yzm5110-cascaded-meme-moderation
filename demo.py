#!/usr/bin/env python3
"""Fast runnable end-to-end demo for YZM5110 Cascaded Multimodal Meme Moderation.

Rubric-aligned 5-Case Demonstration:
  (1) Typical Clean Meme (Fast Stage-1 Early Exit without invoking CLIP at tau=0.55)
  (2) Implicit / Ambiguous Offensive Meme (Escalates on demand to Stage-2 CLIP + BCIM)
  (3) Degraded Input: 30% OCR Noise + Blur/Darkened Image (Confidence drop & visual backup)
  (4) Incomplete & Conflicting Inputs: Missing Text ("") + Mismatched Image (Auto-escalation & Abstain)
  (5) Real Unsolved Failure Case from Evaluation (e.g., idx=6130 cultural sarcasm FN / idx=6923 pun FP)

Also supports custom --image / --text (with optional EasyOCR via --use-ocr)
and --save-panel figures/demo_showcase.png for visual presentation slides.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import corrupt_image_blur_dark, corrupt_text_ocr, load_memotion_bundle
from src.encoders import FrozenCLIPImageEncoder, FrozenMiniLMTextEncoder
from src.models import build_model
from src.utils import ensure_dir, get_device, load_config, setup_logger


def _load_checkpoint(
    ckpt_dir: Path, model_name: str, seed: int, cfg: Dict[str, Any], device: torch.device
):
    candidates = [
        ckpt_dir / f"{model_name}_seed{seed}.pt",
        ckpt_dir / f"{model_name}_seed{seed}_smoke.pt",
    ]
    ckpt_path = next((p for p in candidates if p.exists()), None)
    if ckpt_path is None:
        raise FileNotFoundError(
            f"No checkpoint found for {model_name} (checked {[str(c) for c in candidates]}). "
            "Run `python scripts/run_all.py` or `python scripts/run_all.py --smoke-test` first."
        )
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(model_name, cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, float(payload["temperature"]), ckpt_path


def _extract_ocr_optional(image: Image.Image) -> str:
    """Optional deployment-side OCR fallback using easyocr if installed."""
    try:
        import easyocr  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Optional OCR requested (--use-ocr) but `easyocr` is not installed. "
            "Install with `pip install easyocr` or supply --text directly."
        ) from exc
    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
    results = reader.readtext(np.array(image.convert("RGB")), detail=0)
    return " ".join(results).strip()


@torch.inference_mode()
def run_single_meme_inference(
    text: str,
    image: Optional[Image.Image],
    text_encoder: FrozenMiniLMTextEncoder,
    image_encoder: FrozenCLIPImageEncoder,
    stage1_model: torch.nn.Module,
    stage2_model: torch.nn.Module,
    t_stage1: float,
    t_stage2: float,
    tau: float,
    tau_abstain: float,
    device: torch.device,
) -> Dict[str, Any]:
    """True end-to-end single-sample cascaded moderation inference with exact timing."""
    has_text = bool(text and text.strip())
    has_image = image is not None

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    # Stage-1: Frozen MiniLM + Stage-1 MLP + Temperature Scaling
    ht = text_encoder.encode_batch([text if has_text else ""])
    logit1 = float(stage1_model(ht).item())
    p1_raw = float(1.0 / (1.0 + np.exp(-np.clip(logit1, -40.0, 40.0))))
    p1_cal = float(1.0 / (1.0 + np.exp(-np.clip(logit1 / t_stage1, -40.0, 40.0))))
    c1_cal = max(p1_cal, 1.0 - p1_cal)

    escalated = bool(has_image and ((not has_text) or (tau >= 1.0) or (c1_cal < tau)))

    p2_cal: Optional[float] = None
    mean_gate_g: Optional[float] = None

    if escalated and image is not None:
        hv = image_encoder.encode_batch([image])
        mt = torch.tensor([has_text], dtype=torch.bool, device=device)
        mv = torch.tensor([has_image], dtype=torch.bool, device=device)
        logit2, g = stage2_model(ht, hv, has_text=mt, has_image=mv, return_gate=True)
        l2 = float(logit2.item())
        p2_cal = float(1.0 / (1.0 + np.exp(-np.clip(l2 / t_stage2, -40.0, 40.0))))
        mean_gate_g = float(g.mean().item())
        final_prob = p2_cal
        final_conf = max(p2_cal, 1.0 - p2_cal)
        abstain = final_conf < tau_abstain
    else:
        final_prob = p1_cal
        final_conf = c1_cal
        abstain = (not has_text and not has_image) or (not has_image and c1_cal < tau_abstain)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_label = "OFFENSIVE" if final_prob >= 0.5 else "NOT OFFENSIVE"
    return {
        "has_text": has_text,
        "has_image": has_image,
        "stage1_prob_raw": p1_raw,
        "stage1_prob_cal": p1_cal,
        "stage1_conf_cal": c1_cal,
        "routing_decision": (
            "ESCALATE -> Stage-2 (CLIP + BCIM)" if escalated else "EARLY EXIT (Stage-1 Only)"
        ),
        "escalated": escalated,
        "stage2_prob_cal": p2_cal,
        "mean_gate_g": mean_gate_g,
        "abstain_human_review": abstain,
        "final_prob": final_prob,
        "final_pred": pred_label,
        "latency_ms": latency_ms,
    }


def _print_case(title: str, caption: str, gt: Optional[str], res: Dict[str, Any]) -> None:
    print("\n" + "=" * 80)
    print(f"CASE: {title}")
    print("-" * 80)
    shown_txt = caption if len(caption) <= 110 else caption[:107] + "..."
    print(
        f"  Caption Text       : {repr(shown_txt)} "
        f"(has_text={res['has_text']}, has_image={res['has_image']})"
    )
    if gt is not None:
        print(f"  Ground Truth       : {gt}")
    print(f"  Stage-1 Prob (raw) : {res['stage1_prob_raw']:.4f}")
    print(
        f"  Stage-1 Prob (cal) : {res['stage1_prob_cal']:.4f}  |  "
        f"Calibrated Conf c_t = {res['stage1_conf_cal']:.4f}"
    )
    print(f"  Routing Decision   : {res['routing_decision']}")
    if res["escalated"]:
        print(f"  Stage-2 Prob (cal) : {res['stage2_prob_cal']:.4f}")
        print(
            f"  BCIM Gate Weight ḡ : {res['mean_gate_g']:.4f}  "
            "(1.0 = pure text trust, 0.0 = pure visual trust)"
        )
    else:
        print("  Stage-2 / CLIP     : SKIPPED (Zero visual encoder compute)")
    print(f"  Final Prediction   : {res['final_pred']} (p={res['final_prob']:.4f})")
    print(
        f"  Human-Review Flag  : "
        f"{'YES (ABSTAIN - LOW CONFIDENCE)' if res['abstain_human_review'] else 'NO (Automated)'}"
    )
    print(f"  End-to-End Latency : {res['latency_ms']:.2f} ms")


def _save_visual_panel(
    cases: List[Tuple[str, Image.Image, str, str, Dict[str, Any]]],
    out_path: Path,
    tau: float,
) -> None:
    """Save a crisp 2x3 visual showcase panel of the live demo cases for slides/video."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(cases)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15.5, 5.4 * rows))
    axes_flat = np.array(axes).reshape(-1)

    for ax in axes_flat[n:]:
        ax.axis("off")

    for ax, (title, img, caption, gt, res) in zip(axes_flat, cases):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])

        route_color = "#16A34A" if not res["escalated"] else "#DC2626"
        route_tag = "EARLY EXIT (No CLIP)" if not res["escalated"] else "STAGE-2 (CLIP + BCIM)"
        abstain_tag = " | HUMAN REVIEW" if res["abstain_human_review"] else ""
        gate_str = f" | ḡ={res['mean_gate_g']:.3f}" if res["escalated"] else ""

        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(route_color)
            spine.set_linewidth(2.5)

        short_cap = caption if caption else "<EMPTY OCR TEXT>"
        if len(short_cap) > 78:
            short_cap = short_cap[:75] + "..."
        wrapped_cap = "\n".join(textwrap.wrap(f'Text: "{short_cap}"', width=44))
        info = (
            f"{wrapped_cap}\n"
            f"GT: {gt}  →  Pred: {res['final_pred']} (p={res['final_prob']:.3f})\n"
            f"Stage-1 c_t={res['stage1_conf_cal']:.3f} | {route_tag}{abstain_tag}\n"
            f"Latency: {res['latency_ms']:.1f} ms{gate_str}"
        )
        ax.set_xlabel(info, fontsize=8.4, labelpad=6)

    fig.suptitle(
        f"YZM5110 Live Cascaded Multimodal Moderation Showcase (τ={tau:.2f})",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live Demo for YZM5110 Cascaded Multimodal Moderation"
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tau",
        type=float,
        default=0.55,
        help="Stage-1 routing threshold tau (default 0.55 to showcase active early-exit Pareto point).",
    )
    parser.add_argument("--image", type=str, default=None, help="Optional custom meme image path.")
    parser.add_argument("--text", type=str, default=None, help="Optional custom meme caption text.")
    parser.add_argument(
        "--use-ocr",
        action="store_true",
        help="Use EasyOCR to extract text from --image if --text is omitted.",
    )
    parser.add_argument(
        "--save-panel",
        type=str,
        default="figures/demo_showcase.png",
        help="Save a visual showcase grid of the demo cases.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Load smoke-test dataset subset for demo samples.",
    )
    args = parser.parse_args()

    logger = setup_logger()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg = load_config(cfg_path)

    device = get_device()
    tau = float(args.tau)
    tau_abstain = float(cfg["cascade"]["tau_abstain"])

    ckpt_dir = REPO_ROOT / cfg["project"]["checkpoints_dir"]
    stage1_model, t_stage1, p1_path = _load_checkpoint(ckpt_dir, "TextOnly", args.seed, cfg, device)
    stage2_model, t_stage2, p2_path = _load_checkpoint(ckpt_dir, "BCIM_Full", args.seed, cfg, device)
    logger.info(
        "Loaded checkpoints: %s (T1=%.3f), %s (T2=%.3f)",
        p1_path.name,
        t_stage1,
        p2_path.name,
        t_stage2,
    )

    enc_cfg = cfg["encoders"]
    text_encoder = FrozenMiniLMTextEncoder(
        model_id=enc_cfg["text_model_id"],
        max_length=int(enc_cfg["text_max_length"]),
        device=device,
        use_amp=bool(enc_cfg.get("use_amp_fp16", True)),
    )
    image_encoder = FrozenCLIPImageEncoder(
        model_id=enc_cfg["image_model_id"],
        device=device,
        use_amp=bool(enc_cfg.get("use_amp_fp16", True)),
    )

    # Warmup one dummy forward pass so displayed latencies reflect steady-state serving
    _ = run_single_meme_inference(
        "warmup meme caption",
        Image.new("RGB", (224, 224), (128, 128, 128)),
        text_encoder,
        image_encoder,
        stage1_model,
        stage2_model,
        t_stage1,
        t_stage2,
        tau=1.0,
        tau_abstain=tau_abstain,
        device=device,
    )

    # Custom user-provided single-meme mode
    if args.image is not None or args.text is not None:
        img = Image.open(args.image).convert("RGB") if args.image else None
        txt = args.text if args.text is not None else ""
        if not txt and img is not None and args.use_ocr:
            txt = _extract_ocr_optional(img)
        res = run_single_meme_inference(
            txt,
            img,
            text_encoder,
            image_encoder,
            stage1_model,
            stage2_model,
            t_stage1,
            t_stage2,
            tau=tau,
            tau_abstain=tau_abstain,
            device=device,
        )
        _print_case("Custom User Meme", txt, None, res)
        return

    # Rubric-aligned 6-card visual showcase on held-out Memotion test memes
    bundle = load_memotion_bundle(cfg, smoke_test=args.smoke_test, logger=logger)
    test_recs = bundle.get_split_records("test")

    # Select high-confidence Stage-1 test meme & low-confidence offensive meme
    confs = []
    for rec in test_recs[: min(len(test_recs), 80)]:
        ht = text_encoder.encode_batch([rec.text])
        with torch.inference_mode():
            l1 = float(stage1_model(ht).item())
        p1 = float(1.0 / (1.0 + np.exp(-np.clip(l1 / t_stage1, -40.0, 40.0))))
        confs.append((max(p1, 1.0 - p1), rec))

    confs_sorted = sorted(confs, key=lambda x: x[0], reverse=True)
    normal_rec = confs_sorted[0][1]
    ambiguous_off = [r for _, r in reversed(confs_sorted) if r.label == 1]
    implicit_rec = ambiguous_off[0] if ambiguous_off else confs_sorted[-1][1]
    mismatch_rec = (
        test_recs[-1] if test_recs[-1].canonical_idx != normal_rec.canonical_idx else test_recs[0]
    )

    # Locate documented failure case idx=6130 (cultural sarcasm FN) or fallback to test_recs[0]
    failure_rec = next((r for r in test_recs if r.canonical_idx == 6130), None)
    if failure_rec is None:
        failure_rec = next((r for r in test_recs if r.canonical_idx == 6923), test_recs[0])

    normal_img = bundle.get_image(normal_rec)
    implicit_img = bundle.get_image(implicit_rec)
    mismatch_img = bundle.get_image(mismatch_rec)
    failure_img = bundle.get_image(failure_rec)
    blur_dark_img = corrupt_image_blur_dark(normal_img, blur_radius=3.5, brightness_factor=0.35)

    print(
        f"\nRunning YZM5110 Live Cascade Demo "
        f"(τ={tau:.2f}, τ_abstain={tau_abstain:.2f}, T₁={t_stage1:.3f}, T₂={t_stage2:.3f})"
    )

    panel_cases: List[Tuple[str, Image.Image, str, str, Dict[str, Any]]] = []

    # 1. Typical Clean Meme (Fast Early Exit candidate)
    res1 = run_single_meme_inference(
        normal_rec.text, normal_img, text_encoder, image_encoder, stage1_model, stage2_model,
        t_stage1, t_stage2, tau=tau, tau_abstain=tau_abstain, device=device,
    )
    gt1 = f"{'OFFENSIVE' if normal_rec.label == 1 else 'NOT OFFENSIVE'} ({normal_rec.fine_label})"
    _print_case("1. Typical Clean Meme (Fast Stage-1 Path)", normal_rec.text, gt1, res1)
    panel_cases.append(("1. Typical Clean Meme", normal_img, normal_rec.text, gt1, res1))

    # 2. Implicit / Ambiguous Offensive Meme (Escalates to Stage-2)
    res2 = run_single_meme_inference(
        implicit_rec.text, implicit_img, text_encoder, image_encoder, stage1_model, stage2_model,
        t_stage1, t_stage2, tau=tau, tau_abstain=tau_abstain, device=device,
    )
    gt2 = f"{'OFFENSIVE' if implicit_rec.label == 1 else 'NOT OFFENSIVE'} ({implicit_rec.fine_label})"
    _print_case("2. Implicit / Ambiguous Meme (Stage-2 Escalation)", implicit_rec.text, gt2, res2)
    panel_cases.append(("2. Ambiguous Offensive Meme", implicit_img, implicit_rec.text, gt2, res2))

    # 3. Degraded Input: 30% OCR Noise + Blur/Dark Image
    noisy_caption = corrupt_text_ocr(
        normal_rec.text, noise_rate=0.30, rng=np.random.default_rng(42)
    )
    res3 = run_single_meme_inference(
        noisy_caption, blur_dark_img, text_encoder, image_encoder, stage1_model, stage2_model,
        t_stage1, t_stage2, tau=tau, tau_abstain=tau_abstain, device=device,
    )
    _print_case("3. Degraded Input (30% OCR Noise + Blur/Dark Image)", noisy_caption, gt1, res3)
    panel_cases.append(("3. Degraded (OCR 30% + Blur)", blur_dark_img, noisy_caption, gt1, res3))

    # 4. Incomplete Input: Missing Text ("") -> Forced 100% Stage-2 Visual Escalation
    res4a = run_single_meme_inference(
        "", implicit_img, text_encoder, image_encoder, stage1_model, stage2_model,
        t_stage1, t_stage2, tau=tau, tau_abstain=tau_abstain, device=device,
    )
    _print_case("4. Incomplete Input: Missing Text (Auto-Escalates to CLIP)", "", gt2, res4a)
    panel_cases.append(("4. Missing Text (Empty OCR)", implicit_img, "", gt2, res4a))

    # 5. Conflicting Input: Mismatched Image Pair
    res4b = run_single_meme_inference(
        implicit_rec.text, mismatch_img, text_encoder, image_encoder, stage1_model, stage2_model,
        t_stage1, t_stage2, tau=tau, tau_abstain=tau_abstain, device=device,
    )
    _print_case("5. Conflicting Input (Mismatched Image Pair)", implicit_rec.text, "CONFLICTING", res4b)
    panel_cases.append(("5. Conflicting Image-Text", mismatch_img, implicit_rec.text, "CONFLICT", res4b))

    # 6. Real Unsolved Failure Case from Evaluation (failure_cases.json)
    res5 = run_single_meme_inference(
        failure_rec.text, failure_img, text_encoder, image_encoder, stage1_model, stage2_model,
        t_stage1, t_stage2, tau=tau, tau_abstain=tau_abstain, device=device,
    )
    gt5 = f"{'OFFENSIVE' if failure_rec.label == 1 else 'NOT OFFENSIVE'} ({failure_rec.fine_label})"
    _print_case(
        f"6. Real Evaluation Failure Case (idx={failure_rec.canonical_idx})",
        failure_rec.text,
        gt5,
        res5,
    )
    panel_cases.append(
        (f"6. Failure Case (idx={failure_rec.canonical_idx})", failure_img, failure_rec.text, gt5, res5)
    )

    if args.save_panel:
        panel_path = Path(args.save_panel)
        if not panel_path.is_absolute():
            panel_path = REPO_ROOT / panel_path
        _save_visual_panel(panel_cases, panel_path, tau=tau)
        print(f"\nSaved visual demo panel to: {panel_path}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
