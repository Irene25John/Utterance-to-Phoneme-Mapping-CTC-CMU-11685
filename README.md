# Utterance-to-Phoneme Mapping using CTC | CMU 11685
---

Academic Competition / Project for 11-685: Introduction to Deep Learning (Spring 2026)  
Carnegie Mellon University  
Kaggle Competition: Rank 120/257 · Private Score (Levenshtein distance): 4.84923 **[Utterance to Phoneme Mapping](https://www.kaggle.com/competitions/11785-hw-3-p-2-utterance-to-phoneme-mapping-spring-2026/leaderboard)**

---

## Overview

This project tackles the problem of utterance-to-phoneme alignment, a core challenge in automatic speech recognition (ASR). Given a sequence of acoustic frames extracted from raw speech, the model learns to predict the corresponding sequence of phonemes without requiring frame-level alignment labels. To handle this, the architecture pairs a lightweight convolutional front-end with a deep encoder-decoder network trained using Connectionist Temporal Classification (CTC) loss, which naturally handles the variable-length mapping between input frames and output phonemes. The model was developed and evaluated as part of the CMU 11685 Introduction to Deep Learning course competition (Spring 2026).

---

## Model Architecture

The model follows an encoder-decoder design with a CTC output head:

- **Input:** Batch of MFCC sequences of shape `(B, T, 28)`, zero-padded to the longest utterance in the batch.
- **Conv Front-End:** A small number of Conv2D layers extract local acoustic features from the input spectrogram-like representation. Kept intentionally shallow to avoid over-compressing the time dimension.
- **Encoder:** A stack of bidirectional LSTM or transformer encoder layers that capture long-range temporal dependencies across the full utterance.
- **Decoder / Projection:** A linear projection head maps encoder outputs to the phoneme vocabulary at each timestep.
- **CTC Loss:** During training, CTC loss is computed over the full output sequence against the ground-truth phoneme transcript. This removes the need for explicit frame-to-phoneme alignment.
- **Decoding:** At inference, greedy decoding or beam search is applied to the softmax outputs to produce the final phoneme sequence.

```
Input (B, T, 28)
     |
  Conv2D layers      # local feature extraction
     |
  Encoder (BiLSTM / Transformer)   # sequence modeling
     |
  Linear projection  # (B, T, vocab_size)
     |
  CTC Decode         # phoneme sequence
```

---

## Dataset

The dataset is sourced from the LibriSpeech corpus (Wall Street Journal read-aloud articles) and is provided via Kaggle. All audio has been pre-processed into 28-dimensional Mel-frequency cepstral coefficient (MFCC) frames -- no raw waveform processing is required.

```
data/
├── train-clean-100/
│   ├── mfcc/        # 28,539 utterances → each of shape (T, 28)
│   └── transcript/  # 28,539 label sequences → each of shape (T,)
├── dev-clean/
│   ├── mfcc/        # 2,703 utterances
│   └── transcript/  # 2,703 label sequences
└── test-clean/
    └── mfcc/        # 2,620 utterances (no labels -- Kaggle submission)
```

Each utterance is a variable-length sequence of MFCC frames, and the corresponding transcript is a sequence of integer-encoded phoneme labels. Because input and output lengths differ and alignment is unknown, this is treated as a sequence-to-sequence problem solved with CTC decoding rather than cross-entropy at the frame level.

---

## Important Configs

| Config | Value |
|--------|-------|
| Input features | 28-dim MFCCs |
| Vocabulary size | 42 phoneme classes |
| Loss | CTC Loss (`torch.nn.CTCLoss`) |
| Optimizer | AdamW |
| Batch size | 32 |
| Max epochs | 60 |
| Learning rate schedule | CosineAnnealingLR |
| Conv layers | 2 (minimal, intentional) |
| Encoder depth | Scaled up to compensate for shallow conv |
| Decoding | Beam Search-5 |

---

## Key Learnings

1. **CTC Loss:** Used Connectionist Temporal Classification (CTC) loss to handle the alignment problem between input frames and output phoneme sequences without needing explicit frame-level labels. This is critical for ASR tasks where the number of input frames far exceeds the number of output phonemes and the alignment between them is unknown.

2. **Encoder-Decoder with Minimal Conv Layers:** Rather than stacking many convolutional layers, used a minimal set of Conv2D layers for feature extraction and instead scaled up the parameter count through a deeper encoder-decoder architecture. This kept spatial processing lightweight while allowing the model to learn richer sequence representations, and helped preserve temporal resolution needed for CTC alignment.

3. Beam Search vs Greedy Decoding: Beam search decoding improved phoneme error rate over greedy decoding at inference time by exploring multiple candidate paths through the CTC lattice rather than committing greedily at each step

---

## Result

| Metric | Value |
|--------|-------|
| Leaderboard Score | **4.84923** |
| Rank | **120 / 257** |
| Author | Irene John |

---
