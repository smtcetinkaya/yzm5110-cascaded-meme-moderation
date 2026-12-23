#!/usr/bin/env python3
"""Single CLI entry point to run the full YZM5110 experimental pipeline end-to-end."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure repository root is on sys.path regardless of invocation directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import load_memotion_bundle
from src.encoders import (
    FrozenCLIPImageEncoder,
    FrozenMiniLMTextEncoder,
    extract_or_load_corrupted_test_embeddings,
    extract_or_load_embeddings,
)
from src.evaluate import run_full_evaluation
from src.train import train_all_models_multiseed
from src.utils import get_device, load_config, set_seed, setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YZM5110 Calibrated Cost-Aware Cascaded Multimodal Moderation Pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast end-to-end verification pass (200 samples, 1 seed, 2 epochs).",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip automatic figure generation after evaluation.",
    )
    return parser.parse_args()


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    logger = setup_logger()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg = load_config(cfg_path)

    device = get_device()
    set_seed(int(cfg["project"]["seed_split"]))

    logger.info("=" * 72)
    logger.info(
        "YZM5110 Cascaded Multimodal Moderation | device=%s | smoke_test=%s",
        device,
        args.smoke_test,
    )
    logger.info("=" * 72)

    # 1. Load & deterministically split Hugging Face Memotion 7k dataset
    bundle = load_memotion_bundle(cfg, smoke_test=args.smoke_test, logger=logger)

    # 2. Initialize frozen encoders (MiniLM 384-d + CLIP ViT-B/32 512-d)
    enc_cfg = cfg["encoders"]
    use_amp = bool(enc_cfg.get("use_amp_fp16", True))
    text_encoder = FrozenMiniLMTextEncoder(
        model_id=enc_cfg["text_model_id"],
        max_length=int(enc_cfg["text_max_length"]),
        device=device,
        use_amp=use_amp,
    )
    image_encoder = FrozenCLIPImageEncoder(
        model_id=enc_cfg["image_model_id"],
        device=device,
        use_amp=use_amp,
    )

    # 3. Mode 1: Extract & cache clean embeddings + realistically corrupted raw test embeddings
    splits = extract_or_load_embeddings(
        bundle=bundle,
        text_encoder=text_encoder,
        image_encoder=image_encoder,
        cfg=cfg,
        smoke_test=args.smoke_test,
        logger=logger,
    )
    corrupted_conditions = extract_or_load_corrupted_test_embeddings(
        bundle=bundle,
        clean_test=splits["test"],
        text_encoder=text_encoder,
        image_encoder=image_encoder,
        cfg=cfg,
        smoke_test=args.smoke_test,
        logger=logger,
    )

    # 4. Multi-seed training + post-hoc Temperature Scaling
    trained = train_all_models_multiseed(
        splits=splits,
        cfg=cfg,
        device=device,
        smoke_test=args.smoke_test,
        logger=logger,
    )

    # 5. Run all 6 mandatory evaluations (including Mode 2 raw-input latency profiling)
    run_full_evaluation(
        bundle=bundle,
        splits=splits,
        corrupted_conditions=corrupted_conditions,
        trained=trained,
        text_encoder=text_encoder,
        image_encoder=image_encoder,
        cfg=cfg,
        device=device,
        logger=logger,
    )

    # 6. Generate 300-DPI publication figures and LaTeX tables
    if not args.skip_figures:
        from scripts.generate_figures import generate_all_figures_and_tables

        generate_all_figures_and_tables(
            results_dir=REPO_ROOT / cfg["project"]["output_dir"],
            figures_dir=REPO_ROOT / cfg["project"]["figures_dir"],
            default_tau=float(cfg["cascade"]["default_tau"]),
        )

    elapsed = time.perf_counter() - t_start
    logger.info("=" * 72)
    logger.info("Pipeline finished cleanly in %.1f seconds (%.2f min).", elapsed, elapsed / 60.0)
    logger.info("Results: %s | Figures: %s", cfg["project"]["output_dir"], cfg["project"]["figures_dir"])
    logger.info("=" * 72)


if __name__ == "__main__":
    main()
