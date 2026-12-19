# OmniDoc-RAG

An OCR-free multimodal document retrieval project built in PyTorch. It encodes document page images directly using a `Conv2d` patch projection, 2D rotary position embeddings (2D-RoPE), and a Perceiver Resampler, then scores text-query to document-page relevance with ColBERT-style MaxSim late interaction.

This repository is an undergraduate applied ML engineering project by Nizam ul haq (3rd-year student, Integrated M.Tech in AI, VIT Bhopal University).

## Architecture (actual trained checkpoint: `resampler_v1`)

```
Document Image (3 x 1024 x 1024)                 Query Text
             |                                       |
             v                                       v
Conv2d Patch Stem (32x32, stride 32)       bert-base-uncased (109.5M params)
     (1024 patches x 768)                            |
             |                                       v
SingleLayerPerceiverResampler              Linear (768 -> 768) + LayerNorm + L2
(64 latents, 8 heads, key-only 2D-RoPE)              |
             |                                       |
   L2-normalized latents (64 x 768)        L2-normalized tokens (L x 768)
             |                                       |
             +-------------------+-------------------+
                                 v
                  Masked MaxSim Late Interaction
            Score(Q, D) = sum_l m_l * max_k (q_l . d_k)
                                 |
                                 v
              Symmetric InfoNCE Loss (doc_id masking)
```

Total parameters in `checkpoints/omnidoc_step_12000.pt`: **118,785,793** (`109.5M` in `bert-base-uncased`, `6.35M` in the Perceiver Resampler, `2.36M` in `patch_proj`, `0.59M` in `text_proj`). Stored in `float16`, each page index occupies **96 KB** (`64 x 768 x 2` bytes), a `16x` reduction versus storing all `1,024 x 768` patches (`1,536 KB/page`).

Note: `train_stage2_vlm.py` is currently a CPU-testable visual-prefix prototype using a 1-layer mock `TransformerDecoder`; no pretrained generative VLM or LoRA adapter is trained in this repository yet.

## Measured Results (Held-Out DocVQA)

All numbers below were measured directly from `checkpoints/omnidoc_step_12000.pt` (trained 12,000 steps, epoch 10, final training loss `0.3793`) using `evaluate_benchmarks.py` on Apple M2 Pro (MPS).

### DocVQA Validation (500 unique pages, 1,855 questions)

| Method | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform random (expected) | 0.20% | 1.00% | 2.00% | 4.00% | 0.0136 | — |
| Same checkpoint, mean pooling | 0.65% | 2.53% | 4.64% | — | 0.0259 | 0.0226 |
| OmniDoc-RAG (MaxSim) | **4.15%** | **11.00%** | **15.15%** | **22.26%** | **0.0837** | **0.0896** |

Measured MPS latency on 500 pages: `58.1 ms/page` document encoding, `4.25 ms/query` BERT encoding, `2.09 ms/query` MaxSim scoring.

### Apples-to-Apples vs. OCR BM25 (`nielsr/docvqa_1200_examples` test, 200 pages)

| Method | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Uniform random (expected) | 0.50% | 2.50% | 5.00% | 0.0294 | — |
| OmniDoc-RAG (mean pooling) | 1.00% | 6.50% | 11.50% | 0.0484 | 0.0513 |
| OmniDoc-RAG (MaxSim, no OCR) | 2.50% | 13.00% | 22.00% | 0.0881 | 0.1018 |
| Okapi BM25 (OCR words) | **23.00%** | **66.50%** | **77.00%** | **0.4124** | **0.4951** |

The current model beats random ranking (`6.2x` on 500-page validation) and mean pooling (`3.2x`), and scores highest on structured pages (`form` MRR `0.1584`, `table/list` MRR `0.1065`), but trails OCR + BM25 heavily because its vision stem is a single randomly initialized `Conv2d` layer trained from scratch on ~10k pages. Replacing it with a pretrained vision backbone is the main planned upgrade.

## Repository Layout

```
OmniDoc-RAG/
├── models/
│   ├── rope2d.py                 # 2D rotary position embeddings
│   ├── perceiver.py              # PerceiverResampler (v2) and SingleLayerPerceiverResampler (v1)
│   ├── omni_encoder.py           # Lightweight from-scratch dual-encoder for local tests
│   └── scaled_omni_encoder.py    # BERT + Conv2d + Perceiver dual-encoder with strict checkpoint loader
├── losses/
│   └── contrastive_loss.py       # Symmetric MaxSim InfoNCE with optional doc_id masking
├── data/
│   ├── pdf_processor.py          # PyMuPDF rendering and isotropic image preprocessing
│   └── docvqa_dataset.py         # Dataset wrapper and deterministic fallback collator
├── train_stage1.py               # Local smoke-test training loop (synthetic images)
├── train_scale_pretraining.py    # Scaled DocVQA training with AMP, grad accum, and val eval
├── train_stage2_vlm.py           # Visual-prefix VLM prototype (mock decoder by default)
├── evaluate_benchmarks.py        # Chunked MaxSim retrieval eval and bag-of-words VQA F1/EM
├── app.py                        # Streamlit PDF search and extractive QA demo
├── demo_cli.py                   # CLI scoring script (--pdf or synthetic smoke test)
├── notebooks/                    # Kaggle GPU notebooks (stage 1 & scaled pretraining)
├── docs/
│   ├── MATHEMATICAL_FOUNDATIONS.md
│   └── OmniDoc_RAG_Monograph.pdf   # Technical Project Report (Edition 2)
└── tests/                        # 41 unit and regression tests
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run tests (41 passing)
pytest tests/ -v

# Evaluate the trained checkpoint on cached DocVQA validation pages
python evaluate_benchmarks.py --checkpoint checkpoints/omnidoc_step_12000.pt --num_pages 200

# Score a PDF from the command line
python demo_cli.py --pdf path/to/document.pdf --query "What is the main topic?"

# Launch the Streamlit app
streamlit run app.py
```

## Documentation

- [`docs/OmniDoc_RAG_Monograph.pdf`](docs/OmniDoc_RAG_Monograph.pdf) — full project report (Edition 2) covering architecture, math, setup and usage guide, engineering fixes, DocVQA evaluation results, and diagnostics.
- [`docs/MATHEMATICAL_FOUNDATIONS.md`](docs/MATHEMATICAL_FOUNDATIONS.md) — plain derivation of every equation implemented in the repo.
