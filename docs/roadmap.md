# Development Roadmap

The main idea of this document is to present the current status of the project, define the low-hanging fruit and some more long-term goals that could be attainable for this project. Some of the considerations to place in this document is development that takes into account having edge devices run the inference.

---

## Current State

The project is a pure PyTorch reproduction of the `SB_CNN_SED` model (originally from the [DCASE-models](https://github.com/MTG/DCASE-models) repository).

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | PyTorch data pipeline — Mel-spectrogram extraction, `UrbanSedDataset`, `MinMaxScaler`, preprocessing script | Done |
| 2 | PyTorch model — `SBCNNSed` architecture matching the DCASE reference, validated shapes and forward pass | Done |
| 3 | Training loop — `BCEWithLogitsLoss`, Adam optimizer, early stopping, W&B experiment tracking, checkpointing | Done |
| 4 | Formal evaluation — Segment-based metrics (F1, Error Rate) via `evaluate.py` | Done |
| 5 | Stakeholder demo — `demo.ipynb` notebook for interactive visualization | Done |
| 6 | Inference pipeline — `SoundEventDetector` class with event smoothing, configurable threshold and merge gap | Done |
| 7 | UI & deployment — Gradio web app, Hugging Face Spaces deployment with CI/CD workflow | Done |

**Follow-up work (beyond the reproduction):**

- **Done** — automated test suite (`tests/`): feature extraction, scaler round-trip, model shape,
  training smoke test, and the typed config layer
- **Done** — CI pipeline (`.github/workflows/ci.yml`): `ruff` lint + `pytest` on every push/PR to `main`
- **Done** — Backend API: `GET /api/health` and `POST /api/predict` (`app/api.py`), mounted on the Gradio app
- **In progress** — config-driven architecture: the typed `configs/` tree has landed, but
  `scripts/train.py` and `scripts/evaluate.py` still use hard-coded constants
- **Missing** — a reproducible parity report comparing the PyTorch metrics against the Keras/DCASE baseline

The hardware research document (`docs/node_device.md`) contains a detailed study of low-cost acoustic monitoring devices and is available for reference.

---

## Follow-up Work

These items are ordered by dependency — each phase builds on the previous one.
Phases A and B are complete; Phase C is the current focus.

### Phase A: Code Quality — Done

**A1 — Automated Tests**
A `pytest` suite now covers:
- Feature extraction (shape correctness, numerical stability against reference)
- Scaler (fit, transform, save, load)
- Model architecture (parameter count, intermediate shapes, forward pass, output range)
- Training smoke test (short training run that exercises the full pipeline)

**A2 — CI Pipeline**
A GitHub Actions workflow (`.github/workflows/ci.yml`) runs:
- `ruff` linting on the `src/` and `scripts/` directories
- `pytest` suite on every push and pull request to `main`

This ensures code quality is maintained as new features are added.

### Phase B: Backend API — Done

A lightweight REST API (FastAPI) is live in `app/api.py`:
- Exposes `GET /api/health` (liveness) and `POST /api/predict` (accepts an uploaded audio file, returns `[{event, start, end, confidence}]`)
- Runs inference through the existing `SoundEventDetector` pipeline
- Returns structured JSON predictions (events with class, start time, end time, confidence)
- Is mounted on the existing Gradio UI's FastAPI instance (the Gradio app serves as the frontend)
- Is deployed alongside the Gradio app on Hugging Face Spaces

This enables real-time inference from external applications, automated scripts, or future integrations.

### Phase C: Config-Driven Architecture (Hydra + OmegaConf) — In progress

**Rationale.** The parity report (Phase D) must be *reproducible* and *reusable* — it is the baseline that all future model work will be measured against. The project is heading toward at least two model tracks (an edge-optimized model for on-device inference and a performance-optimized model for cloud double-checks), so the evaluation harness must let us swap models without touching code. We adopt **Hydra + OmegaConf** — the de-facto research-standard configuration framework — as the single configuration layer for training and evaluation.

The typed config tree now lives in `configs/`:

```text
configs/
├── config.yaml            # primary config — declares composition via `defaults`
├── model/sb_cnn.yaml      # current SBCNNSed architecture (as parameters)
├── data/urban_sed.yaml    # paths, folds, class list, scaler
├── features/default.yaml  # mel-spectrogram preprocessing parameters
├── train/default.yaml     # optimizer, LR, epochs, patience, W&B, checkpoint
└── eval/parity.yaml       # evaluation protocol (metrics, threshold, collar)
```

- **Structured configs** — a `@dataclass` schema per group (OmegaConf structured configs) validates types and rejects unknown/typo'd keys at load time, with no silent fallbacks to code defaults.
- **Config as data** — the model is instantiated from `configs/model/*.yaml`; a new variant (edge/cloud) is a new file in that group, with no code changes. The same resolved config can be overridden per run (e.g. `train.learning_rate=3e-4`) or swept via `--multirun`.

**Still to do:** `scripts/train.py` and `scripts/evaluate.py` are not yet migrated onto this tree — they currently read hard-coded constants. The FastAPI/Gradio `app/` and `configs/inference.yaml` stay as they are.

### Phase D: Parity Report — Pending (~1 week)

Produce a formal parity report that:
- Provides a reproducible harness (`scripts/evaluate_parity.py`) built on the Phase C config layer
- Runs any configured model on the URBAN-SED test fold and records metrics (macro/micro F1, Error Rate, per-class breakdown), mirroring the DCASE SB_CNN_SED protocol — **event-based** metrics as the primary comparison, with segment-based metrics as a secondary view
- Re-runs the original Keras baseline (from DCASE-models) on the same data, or references its saved evaluation metrics. Note: the DCASE baseline directory (`DCASE-models/trained_models/SB_CNN_SED/URBAN_SED/test/`) currently holds only `best_weights.hdf5`, `scaler.pickle` and `training.log` — **no saved metrics** — so the baseline numbers must be regenerated or located elsewhere
- Compares both sets of metrics and documents any discrepancies honestly (no pass/fail threshold), as an apples-to-apples reference for all future model work
- Is saved as a document (e.g., `docs/parity_report.md`) for stakeholder review

### Phase E: Model Tracks — Future

Beyond the parity report, the project will develop two model variants — an **edge-optimized** model for on-device inference and a **performance-optimized** model for cloud-side double-checks — both evaluated by the same Phase C/D harness against the parity baseline. Each track is a new `configs/model/*.yaml` plus a retrained checkpoint. See [Further Work](#further-work-no-timeline) for detail.

---

**Dependency order:** `Phase A (Code Quality) → Phase B (Backend API) → Phase C (Config-Driven Architecture) → Phase D (Parity Report) → Phase E (Model Tracks)`

---

## Edge Device Planning

The project includes research on low-cost urban acoustic monitoring hardware, documented in `docs/node_device.md`. This covers:
- Original design (Mydlarz et al., 2016) based on Raspberry Pi Model B+
- Modern equivalent components (Raspberry Pi 5 / Zero 2 W, MEMS microphones)
- Software stack considerations (Raspberry Pi OS Lite, Python acquisition, remote administration)

---

## Further Work (No Timeline)

These are exploratory directions with no fixed delivery date.

### Deeper Model Exploration

- Research current state-of-the-art architectures for Sound Event Detection:
  - CRNN-based models (e.g., DCASE challenge baselines)
  - Transformer / attention-based approaches
  - Convolutional architectures with residual connections
- Develop and train a deeper/larger model on URBAN-SED
- Evaluate against the existing SB_CNN_SED baseline to measure improvement

### Edge-Deployable Model

- Based on the SOTA research above, design a lightweight model variant suitable for low-power devices (Raspberry Pi-class hardware)
- Consider model optimization techniques:
  - Quantization (INT8, FP16)
  - Pruning
  - Knowledge distillation from a larger teacher model
- Target: real-time inference within edge device constraints (CPU-only, limited memory, low power budget)
- This would eventually replace the planning-phase research in `docs/node_device.md` with an implementable solution