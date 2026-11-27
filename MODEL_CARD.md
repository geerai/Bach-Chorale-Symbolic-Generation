# Model Card

## System overview

The project contains two independently trained PyTorch models joined at inference time.

### MelodyLSTM

- 64-dimensional pitch embedding
- two unidirectional LSTM layers
- hidden size 256
- dropout 0.3
- linear next-token head
- 871,472 parameters with the recorded 48-token vocabulary

Generation uses temperature 0.9 and top-k 10 sampling. A sampled soprano is not guaranteed to follow a formal grammar beyond the learned pitch vocabulary.

### HarmonizationLSTM

- 64-dimensional soprano pitch embedding
- 16-dimensional metrical-position embedding
- eight positions per assumed 4/4 bar
- two bidirectional LSTM layers
- hidden size 256 per direction
- dropout 0.3
- independent alto, tenor, and bass heads
- 2,346,256 parameters with the recorded vocabulary

Because the full soprano is known in advance, the bidirectional encoder is valid for the conditioned task. This architecture is not an online harmonizer.

## Optimization

- Adam, learning rate `1e-3`
- batch size 64
- 40 epochs
- cross-entropy loss with padding ignored
- gradient norm clipping at 1.0
- `ReduceLROnPlateau`, patience 4, factor 0.5
- seed 42

## Baselines

- Task 1: Laplace-smoothed unigram pitch model
- Task 2: for each observed soprano token, select the most frequent aligned alto, tenor, and bass tokens in the training set

## Evaluation

Task 1 uses held-out perplexity, pitch-class KL divergence, and repeated n-gram rates. Task 2 uses frame-level pitch accuracy by voice and voice-crossing rate on a selected example.

These metrics are diagnostics rather than complete measures of musical quality. In particular, exact-reference accuracy penalizes valid alternatives, and a low crossing rate can result from under-active lower voices.

## Limitations

- No explicit tonal, chordal, cadential, or phrase representation
- No explicit counterpoint constraints
- Separate lower-voice heads weaken inter-voice dependency modeling
- Small corpus and narrow style
- Fixed metrical-position assumption
- No human evaluation in the recorded experiment

## Appropriate claims

The results support the claim that sequence context improves over frequency-only baselines for these splits and representations. They do not establish human-level Bach composition, superior counterpoint, or stylistic generalization beyond the corpus.
