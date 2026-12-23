# Transfer Learning on Satellite Images (EuroSAT)

Group project repo for the Machine Learning course. We compare CNNs (`ResNet-18` scratch baseline, `ResNet-50`) and Vision Transformers (`ViT-S/16`, `DINOv2 ViT-S/14`) across linear probing, partial fine-tuning, full fine-tuning, and hand-coded PyTorch LoRA on 1%, 10%, and 100% of EuroSAT RGB.

- **Framework:** PyTorch only (no TensorFlow/Keras)
- **Dataset:** EuroSAT RGB (27,000 Sentinel-2 images, 10 classes, fixed 60/20/20 split: 16,200 train / 5,400 val / 5,400 test)
- **References:** Helber et al. (2019) ResNet-50 80/20 = 98.57% ACC; Neumann et al. (2019) 60/20/20 = 99.20% ACC
- **Weights & Biases:** `[add public WandB project URL here]`

## Team & Workload Distribution

| Member | Branch Prefix | Primary Ownership |
| :--- | :--- | :--- |
| Sebastian Rojas | `m1/` | `src/data/`, `src/models/baseline.py` — EuroSAT data pipeline, 3-seed stratified subsets, EDA, augmentations, scratch `ResNet-18` baseline |
| Ivan Khomiakov | `m2/` | `src/models/cnn.py` — Pretrained `ResNet-50` regimes (linear probe, partial, full FT) and Helber et al. (98.57%) reproduction/tuning |
| Oleg Kuchmezov | `m3/` | `src/models/vit.py`, `src/models/lora.py` — `ViT-S/16` & `DINOv2-S/14` regimes, pure-PyTorch `LoRALinear` implementation and comparison |
| Maksim Poksevatkin | `m4/` | `src/engine/`, `src/eval/`, `README.md` — Shared trainer, AMP/Kaggle 2x T4 runner, WandB logging, 3-seed sweeps, tuning, and error analysis |

## Repository Structure

```text
.
├── configs/default.yaml         # Shared experiment config
├── notebooks/run_on_kaggle.ipynb # Thin launcher for Kaggle GPU T4 x2
├── requirements.txt             # PyTorch-only dependencies
└── src/
    ├── data/eurosat.py          # M1: Dataset loading, splits, augmentations
    ├── models/
    │   ├── baseline.py          # M1: Scratch ResNet-18 (64px stem)
    │   ├── cnn.py               # M2: ResNet-50 transfer regimes
    │   ├── vit.py               # M3: ViT-S/16 & DINOv2 transfer regimes
    │   └── lora.py              # M3: Pure-PyTorch LoRALinear module
    ├── engine/trainer.py        # M4: Training loop, AMP, WandB, checkpointing
    └── eval/metrics.py          # M4: Tables, confusion matrices, error analysis
```

## Setup & Reproduction

```bash
pip install -r requirements.txt
```

To run on Kaggle (GPU T4 x2, Internet On):
1. Add `WANDB_API_KEY` (and optionally `HF_TOKEN`) under **Add-ons -> Secrets**.
2. Open `notebooks/run_on_kaggle.ipynb`, set your repo URL, and run all cells (or use **Save & Run All** for multi-seed sweeps).

*(Exact reproduction CLI commands and final result tables will be filled in here as experiments complete.)*

## AI Usage

AI tools used during planning, coding, or writing will be documented here (tool, purpose, and affected files) in accordance with the course AI Tools Policy.
