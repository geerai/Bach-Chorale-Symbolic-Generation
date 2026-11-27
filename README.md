# Bach Chorale Symbolic Generation

An LSTM-based symbolic music system for two connected tasks:

1. **Unconditional soprano generation** — compose a new monophonic melody from a random start token.
2. **Soprano-conditioned harmonization** — generate alto, tenor, and bass for a complete soprano line.

The project was developed as a CSE 153 final project and is presented here as a reproducible research case study rather than a raw notebook export.

[**Open the interactive demo**](https://geerai.github.io/Bach-Chorale-Symbolic-Generation/) · [**Read the case-study PDF**](paper/bach-chorale-symbolic-generation-case-study.pdf)

![Full pipeline generated chorale](docs/assets/images/full-pipeline-generated-chorale.png)

## Research question

Can compact sequence models learn both local melodic continuation and the relationship between a soprano line and three aligned lower voices from a small corpus of Bach chorales?

```text
random pitch → Melody LSTM → generated soprano
                                  ↓
                    soprano + beat position
                                  ↓
                       bidirectional LSTM
                                  ↓
                      alto + tenor + bass
```

## Results at a glance

### Task 1 — unconditional soprano

| Metric | Result |
|---|---:|
| Unigram baseline perplexity | 13.05 |
| LSTM test perplexity | **2.94** |
| Pitch-class KL divergence | 0.3275 |
| Repeated 4-gram rate | 0.437 |
| Repeated 8-gram rate | 0.038 |

The large perplexity reduction shows that the LSTM learned sequential structure beyond global pitch frequency. The 4-gram result also exposes a limitation: short local patterns are reused frequently.

### Task 2 — soprano-conditioned harmonization

| Voice | Majority-vote baseline | LSTM |
|---|---:|---:|
| Alto | 0.289 | **0.408** |
| Tenor | 0.291 | **0.374** |
| Bass | 0.223 | **0.303** |

The LSTM improves frame-level accuracy for every lower voice. On the selected held-out example, its voice-crossing rate is 0.006 versus 0.031 in the Bach reference. That difference should not be interpreted as “better than Bach”: the generated lower voices are often more conservative and less active.

## Data and representation

- Source: four-part Bach chorales distributed through `music21`
- Usable scores: 368
- Split by chorale: 294 train / 37 validation / 37 test
- Voices: soprano, alto, tenor, bass
- Temporal grid: one token every eighth note (`quarterLength = 0.5`)
- Shared vocabulary: 48 tokens, including rest; index 0 is reserved for padding
- Training windows: 64 steps with a 32-step stride

Each voice is represented by the MIDI pitch sounding at every grid position. Repeated tokens therefore represent sustained notes. See [DATA_CARD.md](DATA_CARD.md) for the consequences of this design.

## Models

| | Melody model | Harmonization model |
|---|---|---|
| Parameters | 871,472 | 2,346,256 |
| Input | soprano tokens | soprano + 8-position beat embedding |
| Backbone | 2-layer LSTM | 2-layer bidirectional LSTM |
| Hidden size | 256 | 256 per direction |
| Output | next soprano token | separate alto, tenor, bass logits |
| Loss | next-token cross-entropy | sum of 3 cross-entropy losses |

Both models use Adam at `1e-3`, gradient clipping at `1.0`, dropout `0.3`, and `ReduceLROnPlateau`. The recorded experiment ran for 40 epochs. See [MODEL_CARD.md](MODEL_CARD.md).

## Repository map

```text
├── configs/                    experiment settings
├── docs/                       GitHub Pages research demo
│   └── assets/                 extracted figures, audio, and PDF
├── notebooks/                  workbook provenance and recovery notes
├── paper/                      case-study PDF and build script
├── results/                    machine-readable recorded metrics
├── scripts/
│   ├── train.py                train either or both tasks
│   ├── generate.py             run the complete generation pipeline
│   └── extract_workbook_assets.py
├── src/bach_chorale/
│   ├── data.py                 corpus loading and grid tokenization
│   ├── models.py               both LSTM architectures
│   ├── evaluation.py           baselines and symbolic metrics
│   └── rendering.py            tokens back to music21 scores
└── tests/                      artifact and metric integrity checks
```

## Reproduce the experiment

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python scripts/train.py \
  --config configs/experiment.json \
  --output-dir checkpoints \
  --task all

python scripts/generate.py \
  --checkpoint-dir checkpoints \
  --output-dir generated
```

The training command retrieves the Bach corpus through `music21`; raw corpus files and trained checkpoints are not committed. Generation writes a soprano MIDI, a four-voice MIDI, and decoded token sequences.

## Listening examples

The [demo page](https://geerai.github.io/Bach-Chorale-Symbolic-Generation/) includes six audio examples recovered from the executed course workbook:

- Bach corpus reference
- unconditional generated soprano
- held-out Bach harmonization
- model harmonization for the same soprano
- full-pipeline generated soprano
- full-pipeline generated chorale

Audio is provided as WAV to preserve exactly what was embedded in the original workbook.

## Representation and evaluation limitations

The fixed grid makes alignment and training straightforward, but it is lossy:

- repeated pitch tokens do not distinguish a sustained note from repeated attacks;
- rhythmic information below the eighth-note grid is discarded;
- articulation, dynamics, phrasing, key, chord function, and cadence are not explicit;
- frame accuracy rewards sustained notes repeatedly;
- a musically valid reharmonization is marked wrong whenever it differs from the single Bach reference;
- independent output heads do not explicitly model dependencies among alto, tenor, and bass.

Future work should compare event-based pitch-duration tokens, onset-level and voice-leading evaluation, autoregressive lower voices, and attention-based architectures.

## Portfolio artifacts

- [Interactive case-study website](docs/index.html)
- [Six-page case-study PDF](paper/bach-chorale-symbolic-generation-case-study.pdf)
- [Recorded metrics](results/metrics.json)
- [Reproducible experiment configuration](configs/experiment.json)

## Author

Portfolio repository maintained by **Geer Ai**. The final contribution statement should be updated if the original course project was completed by a team.

## License

Code and original documentation are released under the [MIT License](LICENSE). The Bach source materials are loaded through `music21` and remain subject to their upstream terms.
