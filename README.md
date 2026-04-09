# Offline Transformer-Based Fog Removal for Autonomous Driving

This repository packages the paper, code, notebook, and lightweight result artifacts for the fog-removal study:

**Offline Transformer-Based Fog Removal for Autonomous Driving: A Controlled Study with Sequential Evaluation**

It is a curated subset of a larger workspace. Only the files needed to understand, run, and cite the paper are included here.

## What Is In This Repo

- `paper/fog_dehazing/`
  - final IEEE-style paper PDF and DOCX
  - LaTeX source
  - figures, tables, and bibliography
- `src/minor32/`
  - dehazing runtime
  - CLI and pipeline code
  - metrics and reporting helpers
  - upstream training helpers
- `configs/`
  - DehazeFormer training/evaluation configs used in the study
- `modal_app.py`
  - Modal entrypoint used for remote training/evaluation
- `notebooks/fog_removal_project_showcase.ipynb`
  - project notebook with experiments, figures, and inference walkthrough
- `artifacts/`
  - evaluation JSONs
  - RTTS qualitative outputs
  - notebook demo outputs

## Final Paper

- PDF: `paper/fog_dehazing/fog_dehazing_ieee_10page.pdf`
- DOCX: `paper/fog_dehazing/fog_dehazing_ieee_10page.docx`
- LaTeX entrypoint: `paper/fog_dehazing/ieee_main.tex`

## Main Results

- `15 epochs`: `PSNR 22.93`, `SSIM 0.893`
- `50 epochs`: `PSNR 25.28`, `SSIM 0.911`
- `300 epochs`: `PSNR 27.56`, `SSIM 0.945`

Additional qualitative and descriptive evidence is included for:

- RTTS real-scene image inference
- short sequential offline evaluation
- notebook demo outputs

## Repo Layout

```text
.
├── artifacts/
│   ├── modal_results/
│   ├── notebook_demo/
│   └── rtts_inference/
├── configs/
├── notebooks/
├── paper/
│   └── fog_dehazing/
├── src/
│   └── minor32/
├── modal_app.py
└── pyproject.toml
```

## Local Setup

Use Python `3.11+`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

If you want notebook support too:

```bash
pip install jupyter matplotlib pandas seaborn pillow python-docx
```

## CLI Usage

After installing the package:

```bash
minor32 infer-video \
  --config configs/dehazeformer_s_reside_300ep.yaml \
  --input path/to/input.mp4 \
  --output runs/demo_output.mp4
```

For RTTS-style folder inference:

```bash
minor32 infer-images \
  --input-dir path/to/hazy_images \
  --output-dir runs/rtts_inference \
  --checkpoint path/to/dehazeformer-s.pth \
  --upstream-root external/dehazeformer
```

## Modal Training

Modal-based training/evaluation entrypoints are preserved in `modal_app.py`.

Example:

```bash
modal run modal_app.py --config configs/dehazeformer_s_reside_300ep.yaml --stage train
modal run modal_app.py --config configs/dehazeformer_s_reside_300ep.yaml --stage eval
```

## Notes

- Large training checkpoints are intentionally not committed here.
- This repo keeps the paper-facing artifacts and the reproducibility code, not the entire original workspace.
- The included result files are small enough for GitHub and document the numbers reported in the paper.
