# Data Card

## Source

The experiment uses the Bach corpus exposed by `music21.corpus.getComposer("bach")`. Scores are parsed and retained only when they contain exactly four parts. The executed workbook produced 368 usable SATB chorales.

Raw source files are not copied into this repository. The training script loads them through the installed `music21` package.

## Split policy

The project shuffles complete chorales with seed 42 and then creates an 80/10/10 split:

| Split | Chorales |
|---|---:|
| Train | 294 |
| Validation | 37 |
| Test | 37 |

Windows are created only after this split, so overlapping windows from one chorale cannot appear in multiple splits.

## Representation

Each voice is quantized to a fixed eighth-note grid (`quarterLength = 0.5`). Every grid position records the MIDI pitch currently sounding. Rests use pitch sentinel 0 before vocabulary encoding; token index 0 is reserved for padding.

The four voice sequences are truncated to the length of the shortest voice to preserve alignment. Scores shorter than 32 grid steps are removed. A shared pitch vocabulary is learned across all voices.

## Recorded statistics

- 368 aligned chorales
- 18,708 soprano note events before grid expansion
- soprano MIDI range 57–81
- average score length 54.3 quarter notes
- 48-token shared vocabulary

## Known limitations

1. Grid repetition conflates sustain and re-articulation.
2. Quantization discards rhythmic detail below an eighth note.
3. Dynamics, articulation, expressive timing, key, chord, cadence, and phrase boundaries are not encoded.
4. Taking the highest pitch of an unexpected chord object reduces a polyphonic event to one pitch.
5. Truncating to the shortest voice can discard unmatched endings.
6. The corpus represents one narrow historical style and should not be treated as a general model of harmony.

## Intended use

This dataset pipeline is intended for a small educational experiment in symbolic melody modeling and soprano-conditioned SATB generation. It is not intended for musicological attribution, stylistic authentication, or claims about universal compositional practice.
