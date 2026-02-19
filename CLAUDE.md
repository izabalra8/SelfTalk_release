# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SelfTalk is a PyTorch implementation of the ACM MM 2023 paper "SelfTalk: A Self-Supervised Commutative Training Diagram to Comprehend 3D Talking Faces". It generates 3D talking face animations from speech audio using self-supervised multimodal alignment.

## Environment Setup

```bash
conda create -n selftalk python=3.8.8
conda activate selftalk
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 \
  --extra-index-url https://download.pytorch.org/whl/cu113
pip install -r requirements.txt
# Also requires: ffmpeg (system), MPI-IS/mesh (psbody) library
```

The model downloads `jonatasgrosman/wav2vec2-large-xlsr-53-english` from HuggingFace on first run (used for both audio encoding in `SelfTalk.py` and inference in demo scripts). Data loading uses `facebook/wav2vec2-large-960h-lv60-self` separately.

## Common Commands

**Training (VOCASET defaults are hardcoded in `main.py`; just run):**
```bash
python main.py
# Or override subjects/paths explicitly:
python main.py --dataset vocaset --vertice_dim 15069 --feature_dim 512 --period 30 \
  --train_subjects "FaceTalk_170728_03272_TA FaceTalk_170904_00128_TA FaceTalk_170725_00137_TA FaceTalk_170915_00223_TA FaceTalk_170811_03274_TA FaceTalk_170913_03279_TA FaceTalk_170904_03276_TA FaceTalk_170912_03278_TA" \
  --val_subjects "FaceTalk_170811_03275_TA FaceTalk_170908_03277_TA" \
  --test_subjects "FaceTalk_170809_00138_TA FaceTalk_170731_00024_TA"

# BIWI (uncomment BIWI block in main.py instead):
python main.py --dataset BIWI --vertice_dim 70110 --feature_dim 1024 --period 25 \
  --train_subjects "F2 F3 F4 M3 M4 M5" --val_subjects "F2 F3 F4 M3 M4 M5" \
  --test_subjects "F1 F5 F6 F7 F8 M1 M2 M6"
```

Checkpoints are saved every 25 epochs to `{dataset}/{save_path}_{feature_dim}_{timestamp}/`. TensorBoard logs go to `log/`.

**Testing (generates .npy predictions from test set):**
```bash
python test.py --save_path vocaset/save_512_MM_DD_HH_MM --max_epoch 100
```
Note: `--save_path` must be the full checkpoint directory path (including dataset prefix and timestamp).

**Inference Demo (runs model + renders video in one step):**
```bash
python demo_voca.py --wav_path "demo/wav/test.wav" --subject FaceTalk_170908_03277_TA
python demo_BIWI.py --wav_path "demo/wav/test.wav" --subject M1
```
Both demo scripts expect a pretrained `.pth` file at `{dataset}/{model_name}.pth` (default: `vocaset/vocaset.pth`, `BIWI/BIWI.pth`).

**Rendering predictions to video (from pre-saved .npy files):**
```bash
python render.py --dataset vocaset --vertice_dim 15069 --fps 30
# Reads from {dataset}/result/, writes to {dataset}/output/
```

**Data preprocessing:**
```bash
python vocaset/process_voca_data.py           # VOCASET
python BIWI/data_preprocess/video2audio.py     # BIWI: extract audio
python BIWI/data_preprocess/load_mat_to_multiple_vert_np.py  # BIWI: convert vertices
python BIWI/data_preprocess/load_mat_to_template_pkl.py      # BIWI: build template pkl
```

## Architecture

### Data Flow

`WAV file (16kHz)` → `Wav2Vec2 feature extractor` → `linear interpolation (50fps→30/25fps)` → `TransformerDecoder` → `vertex offsets` → `+ subject template` → `predicted vertices (seq_len × V × 3)`

During training, a frozen `Wav2Vec2ForCTC` (text encoder) also processes the audio to provide self-supervised targets for the lip alignment loss.

### Core Components

- **`SelfTalk.py`** — Main model. Two methods: `forward()` (training, returns 6 outputs including losses) and `predict()` (inference, returns 3 outputs). Handles both VOCASET and BIWI topologies with different `lip_mask`, `lip_map`, and `audio_feature_map` dimensions.

- **`wav2vec.py`** — Subclasses HuggingFace `Wav2Vec2Model` and `Wav2Vec2ForCTC`. `Wav2Vec2Model.forward()` applies `linear_interpolation` from 50fps to the target fps. CNN feature extractor is frozen; transformer layers fine-tune.

- **`main.py`** — Training loop with gradient accumulation. 4 weighted losses: vertex position (×1000), vertex velocity (×1000), lip-text feature alignment (×0.001), CTC lip-reading (×0.0001). BIWI config is commented out in `main()` — uncomment instead of passing CLI args.

- **`data_loader.py`** — Loads all WAVs eagerly into memory. VOCASET vertices are subsampled `[::2, :]` (60fps→30fps). Batch size is fixed at 1.

- **`render.py`** — Standalone renderer for `.npy` prediction files; uses `osmesa` OpenGL backend. `demo_voca.py` uses `egl`; `demo_BIWI.py` uses `osmesa`.

### Key Design Decisions

- **Temporal bias**: ALiBi (Attention with Linear Biases) from FaceFormer for positional encoding — implemented in `init_biased_mask()` and `inputRepresentationAdjustment()` in `SelfTalk.py`.
- **Self-supervised alignment**: CTC loss + lip feature loss enforce speech-lip consistency without text labels. The text encoder (`Wav2Vec2ForCTC`) is fully frozen during training.
- **Template-based deformation**: Model predicts additive offsets from per-subject neutral mesh (`templates.pkl`), not absolute positions.
- **Lip masks**: `vocaset/FLAME_masks.pkl` (254 lip vertices) and `BIWI/BIWI_lip.pkl` (4996 lip vertices) define which vertices feed into the self-supervised losses.

### Dataset Structure

```
{dataset}/
  wav/              # WAV audio files (16kHz), named {subject}_{sentence_id:02d}.wav
  vertices_npy/     # Ground-truth vertex arrays, {subject}_{sentence_id:02d}.npy
  templates.pkl     # Per-subject neutral mesh templates
  templates/        # PLY mesh files for rendering (FLAME_sample.ply or BIWI.ply)
  {save_path}_*/    # Checkpoint directories (created during training)
  result/           # Prediction .npy files (created by test.py)
  output/           # Rendered videos (created by render.py)
```

VOCASET train/val/test sentence splits: train=sentences 1–40, val=sentences 21–40, test=sentences 21–40 (val/test share sentences but differ by subject).
BIWI splits: train=1–32, val=33–36, test=37–40.

### Key CLI Parameters

| Parameter | VOCASET | BIWI |
|---|---|---|
| `--vertice_dim` | 15069 (5023×3) | 70110 (23370×3) |
| `--feature_dim` | 512 | 1024 |
| `--period` | 30 | 25 |
| `--fps` (render) | 30 | 25 |
