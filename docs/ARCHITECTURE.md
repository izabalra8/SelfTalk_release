# ARCHITECTURE.md

SelfTalk generates 3D talking face animations (mesh vertex sequences) from raw speech audio. It is self-supervised: no text transcriptions or lip-sync labels are required at training time. Instead, speech-lip coherence is enforced through a commutative (round-trip) consistency loop between a face motion branch and a speech recognition branch.

---

## High-Level Data Flow

```
Raw Audio (16 kHz WAV)
        │
        ▼
  Wav2Vec2Processor          ← feature normalization (HuggingFace)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│                        SelfTalk model                     │
│                                                           │
│  audio_encoder (Wav2Vec2Model)   text_encoder (W2V2CTC)   │
│    ↓ hidden states (50 fps)        ↓ text hidden states   │
│    ↓ frame-rate interpolation      ↓ text logits          │
│    ↓ audio_feature_map (Linear)                           │
│    ↓ TransformerDecoder                                   │
│    ↓ vertice_map_r (Linear)                               │
│    ↓ vertex offsets + template                            │
│    ↓                                                      │
│  Predicted 3D vertex sequence     Lip feature extraction  │
│                  │                        │               │
│                  └────────┬───────────────┘               │
│                           ▼                               │
│                   Transformer (lip_features)              │
│                           ↓                               │
│                   lm_head → character logits              │
└───────────────────────────────────────────────────────────┘
        │
        ▼
  NPY file (T × V × 3)
        │
        ▼
  Rendering pipeline (pyrender + ffmpeg) → MP4 video
```

---

## Module Details

### `wav2vec.py` — Audio Encoder

Subclasses HuggingFace `Wav2Vec2Model` and `Wav2Vec2ForCTC` with two additions:

1. **Frame-rate interpolation** — the CNN feature extractor produces embeddings at ~50 fps. During `forward()`, `linear_interpolation()` resamples them to match the mesh capture rate before the transformer encoder runs:
   - VOCASET: 50 fps → 30 fps (done inside `Wav2Vec2Model.forward`, using `frame_num` from ground truth)
   - BIWI: remains at 50 fps inside the encoder; downsampled afterward in `SelfTalk.forward` via `inputRepresentationAdjustment`

2. **SpecAugment** — time and feature masking applied during training when `config.apply_spec_augment` is set, for regularization.

The CNN feature extractor weights are frozen (`_freeze_parameters()`). The transformer layers are fine-tuned end-to-end.

---

### `SelfTalk.py` — Core Model

#### Initialization

Two encoder instances share the same pretrained checkpoint (`jonatasgrosman/wav2vec2-large-xlsr-53-english`):

| Instance | Role | Gradient |
|---|---|---|
| `audio_encoder` (`Wav2Vec2Model`) | Encodes audio → face motion features | CNN frozen, transformer trained |
| `text_encoder` (`Wav2Vec2ForCTC`) | Encodes audio → speech recognition features + logits | Fully frozen (teacher) |

The frozen `text_encoder` acts as the self-supervised teacher: its hidden states provide a target for the lip feature branch, and its output logits provide pseudo-labels for CTC training.

#### Key learnable components

| Layer | Input dim | Output dim | Purpose |
|---|---|---|---|
| `audio_feature_map` | 1024 (vocaset) / 2048 (BIWI) | `feature_dim` | Project encoder output to decoder dim |
| `TransformerDecoder` (1 layer, 4 heads) | `feature_dim` | `feature_dim` | Temporal face motion modeling |
| `vertice_map_r` | `feature_dim` | `vertice_dim` | Decode features → vertex offsets |
| `lip_map` | 254×3 (vocaset) / 4996×3 (BIWI) | 1024 | Project lip vertices → speech feature space |
| `transformer` (full Transformer) | 1024 | 1024 | Self-attention over lip motion sequence |
| `lm_head` | 1024 | 33 | CTC character classification head |

`vertice_map_r` is zero-initialized so training starts from the neutral template.

#### `forward()` — Training pass

```
audio → audio_encoder → hidden_states (at mesh fps)
      → audio_feature_map → vertice_input
      → TransformerDecoder(query=vertice_input, memory=vertice_input)
      → vertice_map_r → vertex_offsets
      → + template → vertice_out          ← predicted vertex sequence

audio → text_encoder → text_hidden_states, text_logits  (frozen teacher)

vertice_out[:, :, lip_mask, :] → lip_out → lip_map → lip_offset
lip_offset (upsampled to 50 fps) → transformer → lip_features
lip_features → lm_head → logits (character probabilities)
```

Returns: `(vertice_out, vertice_gt, lip_features, text_hidden_states, logits, text_logits)`

#### `predict()` — Inference pass

Same as `forward()` but without ground truth vertices. Frame-rate adjustment happens inline for BIWI (reshape trick instead of `inputRepresentationAdjustment`).

#### `inputRepresentationAdjustment()`

Handles alignment between audio embedding length and vertex sequence length when fps ratios are non-integer. For BIWI (50→25, factor=2): reshapes embeddings from `(1, T, 1024)` to `(1, T//2, 2048)` by concatenating adjacent frames—effectively halving temporal resolution while doubling feature width.

#### `init_biased_mask()` — ALiBi Temporal Bias

Constructs an additive causal attention bias (borrowed from FaceFormer/ALiBi) that encodes periodic temporal structure. The `period` argument (30 for VOCASET, 25 for BIWI) corresponds to the mesh frame rate and controls the bias periodicity. Applied as the `tgt_mask` in the TransformerDecoder.

---

### `main.py` — Training Loop

**Optimizer**: Adam on all parameters with `requires_grad=True`. The text encoder and CNN feature extractor are excluded.

**Loss function** (combined, single backward pass):

```
L = 1000 * L1 + 1000 * L2 + 0.001 * L3 + 0.0001 * L4
```

| Loss | Formula | Supervises |
|---|---|---|
| L1 — vertex position | MSE(vertice_out, vertice_gt) | Absolute 3D position accuracy |
| L2 — vertex velocity | MSE(Δvertice_out, Δvertice_gt) | Temporal smoothness / motion dynamics |
| L3 — lip-speech alignment | MSE(lip_features, text_hidden_states) | Lip motion ↔ speech content correspondence |
| L4 — CTC lip-reading | CTC(logits, pseudo_labels_from_text_encoder) | Lip motion encodes recognizable speech |

L3 and L4 together form the "commutative" loop: lip motion must be consistent enough with the audio that it can be decoded back into text by the same model that processes the audio directly.

**Pseudo-labels for L4**: `text_logits` (from frozen `text_encoder`) are decoded to text strings via `Wav2Vec2Processor.batch_decode`, then re-tokenized. This avoids needing ground-truth transcripts.

**Checkpoints**: saved every 25 epochs to `{dataset}/{save_path}_{feature_dim}_{timestamp}/`.

**TensorBoard**: logs `train/loss1–4`, `train/loss`, `train/lr`, and `val_loss` per epoch.

---

### `data_loader.py` — Dataset

- Batch size is fixed at 1 (each sample is a full utterance of variable length).
- Audio loaded at 16 kHz with `librosa`, processed through `Wav2Vec2Processor` (from `facebook/wav2vec2-large-960h-lv60-self` — note: different checkpoint from the model).
- VOCASET vertices are subsampled `[::2, :]` (every other frame) to go from 60 fps to 30 fps.
- Train/val/test split is determined by two independent axes: **subject ID** (passed via CLI) and **sentence ID** (hardcoded ranges per dataset).

**Sentence ID splits**:

| Dataset | Train sentences | Val sentences | Test sentences |
|---|---|---|---|
| VOCASET | 1–40 | 21–40 | 21–40 |
| BIWI | 1–32 | 33–36 | 37–40 |

---

### Rendering Pipeline

Two separate rendering entry points exist:

**`render.py`** — Post-training batch renderer. Reads predicted `.npy` files from the test result directory and renders each to an MP4 (without audio). Uses `osmesa` as the OpenGL backend.

**`demo_voca.py` / `demo_BIWI.py`** — End-to-end inference + render. Runs the model, saves `.npy`, then calls `render_sequence_meshes()` which:
1. Renders each frame with `pyrender` (800×800, metallic grey material, 5-point directional lighting)
2. Writes frames to a temporary MP4 with OpenCV
3. Muxes audio onto the video with `ffmpeg`

Also exports per-frame `.obj` mesh files via `output_sequence_meshes()`.

Camera parameters differ between datasets: BIWI uses a wider field of view (`f = 4754/8`) vs. VOCASET (`f = 4754/2`).

---

## Dataset Topology Differences

| Property | VOCASET | BIWI |
|---|---|---|
| Mesh topology | FLAME (5,023 vertices) | BIWI-specific (23,370 vertices) |
| `vertice_dim` | 15,069 | 70,110 |
| Capture FPS | 60 (subsampled to 30) | 25 |
| `feature_dim` | 512 | 1024 |
| `period` (ALiBi) | 30 | 25 |
| `audio_feature_map` input | 1024 | 2048 |
| Lip mask source | `vocaset/FLAME_masks.pkl` → "lips" key (254 verts) | `BIWI/BIWI_lip.pkl` (4,996 verts) |
| Template mesh | `vocaset/templates/FLAME_sample.ply` | `BIWI/BIWI.ply` |

---

## Pretrained Models Used

| Checkpoint | Where used | Frozen? |
|---|---|---|
| `jonatasgrosman/wav2vec2-large-xlsr-53-english` | `audio_encoder` (Wav2Vec2Model) | CNN only |
| `jonatasgrosman/wav2vec2-large-xlsr-53-english` | `text_encoder` (Wav2Vec2ForCTC) | Fully |
| `facebook/wav2vec2-large-960h-lv60-self` | `Wav2Vec2Processor` in data loader | N/A (preprocessing) |

All checkpoints are downloaded automatically from HuggingFace Hub on first use.
