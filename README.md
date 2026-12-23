# Calibrated Cost-Aware Cascaded Multimodal Moderation with Cross-Modal Interaction Gating for Implicitly Offensive Memes

**Course:** YZM5110 — Multimodal Learning Practical Project  
**Author:** Samet Çetinkaya (`26526003`)  
**Task:** Binary Offensive Meme Detection (`0 = Not Offensive`, `1 = Offensive`) on **Memotion 7k**  
**Public Repository:** https://github.com/smtcetinkaya/yzm5110-cascaded-meme-moderation  
**Pinned Submission Tag:** `v1.0-submission` (`https://github.com/smtcetinkaya/yzm5110-cascaded-meme-moderation/tree/v1.0-submission`)

---

## 1. Overview & Original Contribution

Online content moderation teams face massive meme streams where toxicity is often **implicit**—the caption alone or image alone appears benign, yet their cross-modal combination is sarcastic, mocking, or offensive. Running heavy vision-language models on every upload is computationally expensive, whereas naive feature concatenation fails to model explicit cross-modal contradiction and degrades sharply under OCR noise or missing modalities.

We propose and rigorously evaluate a two-part multimodal architecture:

1. **Bidirectional Cross-Modal Interaction & Reliability Gate (BCIM):**
   - Projects frozen text embeddings ($h_t \in \mathbb{R}^{384}$ from `sentence-transformers/all-MiniLM-L6-v2`) and frozen visual embeddings ($h_v \in \mathbb{R}^{512}$ from `openai/clip-vit-base-patch32`) into a shared 256-d latent space $(z_t, z_v)$.
   - Computes explicit cross-modal alignment and incongruity cues: $u = [z_t,\; z_v,\; z_t \odot z_v,\; |z_t - z_v|] \in \mathbb{R}^{1024}$.
   - Learns a reliability/modality gate $g = \sigma(W_g u) \in (0, 1)^{256}$ to fuse $z_{\text{gated}} = g \odot z_t + (1 - g) \odot z_v$ with $[z_t \odot z_v,\; |z_t - z_v|]$.
   - Trained with **Modality Dropout** ($p = 0.15$) so the fusion head degrades gracefully under missing or degraded modalities.

2. **Temperature-Calibrated Cascaded Modality Routing (CMR):**
   - **Stage-1 (Fast Text Exit):** Lightweight MLP over frozen MiniLM embeddings calibrated via post-hoc **Temperature Scaling** ($T > 0$ fitted on validation NLL).
   - High-confidence memes ($c_t = \max(p_t, 1 - p_t) \ge \tau$ with non-empty text) **early-exit** without invoking CLIP.
   - Ambiguous ($c_t < \tau$) or missing-text memes **escalate to Stage-2** (CLIP ViT-B/32 + BCIM).
   - Escalated predictions with Stage-2 confidence below $\tau_{\text{abstain}} = 0.60$ trigger an **Abstention / Human-Review flag**.

---

## 2. Repository Structure

```text
yzm5110-cascaded-meme-moderation/
├── .gitignore
├── README.md
├── requirements.txt
├── demo.py                                     # 6-case live CLI demo + visual showcase panel generator
├── configs/
│   └── default.yaml                            # Hyperparameters, model IDs, seeds, thresholds
├── src/
│   ├── __init__.py
│   ├── data.py                                 # HF Memotion 7k loader, schema resolver, deterministic split, raw corruptions
│   ├── encoders.py                             # Frozen MiniLM & CLIP ViT-B/32 wrappers, embedding cache
│   ├── models.py                               # Baselines, ablations, BCIMFusion, TemperatureScaler, CascadedRouter
│   ├── train.py                                # Multi-seed training loop, validation selection, temperature fitting
│   ├── evaluate.py                             # All 6 mandatory evaluations + raw-input latency/VRAM profiler
│   └── utils.py                                # Deterministic seeding, metrics (Macro-F1, AUROC, ECE, FNR), logging
├── scripts/
│   ├── run_all.py                              # Single CLI entry point for full end-to-end reproduction
│   └── generate_figures.py                     # Generates 6 publication-ready 300-DPI figures & LaTeX tables
├── notebooks/
│   ├── YZM5110_Colab_Runner.ipynb              # Complete 3-seed Colab GPU training & evaluation runner
│   └── YZM5110_Live_Demo_and_Recording.ipynb   # Interactive 6-case visual showcase + Gradio live presentation app
├── report/
│   ├── Samet_Çetinkaya_YZM5110_Practical_Project.pdf               # Final 8-page two-column academic report
│   └── Samet_Çetinkaya_YZM5110_Practical_Project_Presentation.pptx # Concise 8-slide 16:9 presentation deck
├── results/                                    # Saved 3-seed JSON/CSV metrics, splits, latency profile, failure cases & LaTeX tables
│   ├── calibration_ablation.json
│   ├── failure_cases.{json,csv}
│   ├── gate_distributions.json
│   ├── latex_tables.tex
│   ├── main_metrics.{json,csv}
│   ├── resource_profile.json
│   ├── split_indices.json
│   ├── stress_tests.{json,csv}
│   ├── summary_tables.md
│   └── threshold_sweep.{json,csv}
└── figures/                                    # Publication-ready 300-DPI PNG/PDF figures & live demo showcase
    ├── demo_showcase.png
    ├── fig1_architecture.{png,pdf}
    ├── fig2_model_comparison.{png,pdf}
    ├── fig3_pareto_latency_quality.{png,pdf}
    ├── fig4_calibration_reliability.{png,pdf}
    ├── fig5_robustness_stress_tests.{png,pdf}
    └── fig6_gate_analysis.{png,pdf}
```

---

## 3. Data Access & Training vs. Deployment Gap

- **Dataset:** Memotion 7k fetched automatically via Hugging Face `datasets` with **no Kaggle API key required**:
  - Primary verified public mirror: `mteb/MMSoc_Memotion_corrected` (6,991 memes; columns `image`, `text_ocr`, `text_corrected`, `offensive`).
  - Automatic fallbacks: `Ahren09/MMSoc_Memotion` and `QCRI/MemeLens` (`offensive_en__memotion`).
- **Label Mapping:** `not_offensive` $\rightarrow$ `0`; `{slight, very_offensive, hateful_offensive}` $\rightarrow$ `1`.
- **Deterministic Split:** Single stratified 70% train / 15% validation / 15% test split (`seed=42`) saved to `results/split_indices.json` so every baseline, ablation, and random seed (`42, 1024, 2026`) is evaluated on the exact same held-out test set.
- **Training vs. Deployment Gap:** Memotion supplies pre-extracted OCR captions (`text_corrected`/`text_ocr`). In production moderation, an OCR service runs before Stage-1 and may emit noisy or empty text. We explicitly evaluate this gap using realistic raw-text character OCR corruptions (15% and 30%), empty-text inputs, and optional `--use-ocr` EasyOCR fallback in `demo.py`.

---

## 4. Setup & Exact Run Commands

### Option A: Google Colab GPU (Recommended — Zero Local Setup)
1. Upload `notebooks/YZM5110_Colab_Runner.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 / L4 / A100 GPU**.
3. Run all cells top-to-bottom. The notebook installs dependencies, runs `--smoke-test`, executes the full 3-seed pipeline, renders all 6 figures inline, runs `demo.py`, and packages `yzm5110_outputs.zip` for download.

### Option B: Local / Cloud GPU Environment (Python 3.10–3.12)

```bash
# 0. Clone pinned submission tag
git clone --branch v1.0-submission https://github.com/smtcetinkaya/yzm5110-cascaded-meme-moderation.git
cd yzm5110-cascaded-meme-moderation

# 1. Create environment & install pinned dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Fast end-to-end smoke test (<60 seconds on GPU: 200 samples, 1 seed, 2 epochs)
python scripts/run_all.py --smoke-test

# 3. Full 3-seed reproducible pipeline + true raw-input latency benchmark + 6 figures
python scripts/run_all.py --config configs/default.yaml

# 4. Regenerate figures & LaTeX tables independently from saved results/*.json
python scripts/generate_figures.py --results-dir results --figures-dir figures

# 5. Run live interactive demonstration (6-case showcase + visual panel at Pareto tau=0.55)
python demo.py --config configs/default.yaml --tau 0.55 --save-panel figures/demo_showcase.png

# Optional: run demo on a custom meme image + caption (or --use-ocr if easyocr is installed)
python demo.py --image path/to/meme.jpg --text "Your caption here" --tau 0.55
```

### Option C: Live Presentation Web UI (Gradio on Google Colab) & Fallback Recording
1. Upload `notebooks/YZM5110_Live_Demo_and_Recording.ipynb` to Google Colab with a **T4 GPU** and click **Runtime → Run all**.
2. The notebook loads trained Stage-1 & Stage-2 checkpoints (or auto-trains seed 42 in ~90 seconds on a fresh runtime), renders the 6-card visual panel (`figures/demo_showcase.png`), and launches an interactive **Gradio Web App (`share=True`)** with presets for clean early-exit, implicit offensive escalation, 30% OCR noise, Blur+Dark, missing modalities, conflicting pairs, and documented failure cases (`idx=6130`, `idx=6923`, `idx=263`).
3. Record a 3.5–4.5 minute screen capture of the Gradio app (covering typical early-exit, 30% OCR + blur escalation, missing text/image, conflicting pair, and failure cases `idx=6130` / `idx=263`) as a fallback in case live Wi-Fi or GPU quota is unavailable during the presentation.

---

## 5. Resource Requirements & Reproducibility Limits

- **Hardware Tested:** Google Colab NVIDIA GPU (T4 / L4 class, 15–24 GB VRAM) and ~12 GB CPU RAM. Full 3-seed pipeline + raw-input latency profiling + stress tests runs in ~10–15 minutes on a T4 GPU.
- **Two-Mode Speed Architecture:**
  - *Cached Embedding Mode* (`cache/embeddings.pt`) caches frozen MiniLM and CLIP features once for fast, reproducible multi-seed head training.
  - *True End-to-End Raw-Input Mode* measures inference latency (mean, p50, p95 ms/sample, peak VRAM, CPU RAM) strictly from raw text strings and raw PIL images with GPU warmup and `torch.cuda.synchronize()`—never on cached embeddings. Likewise, all stress-test corruptions are applied to raw captions and raw PIL images before re-encoding.
- **External Dependencies & Reproducibility Limits:** Pretrained weights (`sentence-transformers/all-MiniLM-L6-v2`, `openai/clip-vit-base-patch32`) and the Memotion dataset are fetched from Hugging Face Hub. Exact bit-level determinism can vary slightly across CUDA driver/cuDNN versions or if upstream Hugging Face Hub artifacts are modified; all deterministic split indices, configs, seeds (`42, 1024, 2026`), and raw JSON/CSV metrics are saved in `results/` to ensure auditability.
