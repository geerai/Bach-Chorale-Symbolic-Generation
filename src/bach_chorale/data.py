"""Dataset loading, grid representation, and PyTorch datasets."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
from music21 import chord, corpus, note
from torch.utils.data import Dataset

REST_PITCH = 0
QUANTIZE = 0.5
VOICE_NAMES = ("Soprano", "Alto", "Tenor", "Bass")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_four_part_bach_chorales() -> list:
    """Load the 368 four-part Bach scores used in the course experiment."""
    scores = []
    for path in corpus.getComposer("bach"):
        try:
            score = corpus.parse(path)
            if len(score.parts) == 4:
                scores.append(score)
        except Exception:
            continue
    return scores


def voice_to_grid(part, q: float = QUANTIZE) -> list[int]:
    """Quantize one monophonic voice to a repeated-pitch time grid."""
    sequence: list[int] = []
    for element in part.flatten().notesAndRests:
        steps = max(1, round(float(element.quarterLength) / q))
        if isinstance(element, note.Note):
            pitch = element.pitch.midi
        elif isinstance(element, chord.Chord):
            pitch = element.pitches[-1].midi
        else:
            pitch = REST_PITCH
        sequence.extend([pitch] * steps)
    return sequence


def scores_to_aligned_grids(scores: Iterable, minimum_steps: int = 32) -> list:
    """Convert scores to aligned SATB grids, truncating to the shortest voice."""
    aligned = []
    for score in scores:
        try:
            voices = [voice_to_grid(score.parts[index]) for index in range(4)]
            length = min(map(len, voices))
            if length >= minimum_steps:
                aligned.append(tuple(voice[:length] for voice in voices))
        except Exception:
            continue
    return aligned


@dataclass(frozen=True)
class PitchVocabulary:
    pitch_to_index: dict[int, int]
    index_to_pitch: dict[int, int]

    @classmethod
    def from_sequences(cls, sequences: Sequence) -> "PitchVocabulary":
        pitches = sorted(
            {pitch for voices in sequences for voice in voices for pitch in voice}
        )
        pitch_to_index = {pitch: index + 1 for index, pitch in enumerate(pitches)}
        index_to_pitch = {index: pitch for pitch, index in pitch_to_index.items()}
        return cls(pitch_to_index, index_to_pitch)

    @property
    def size(self) -> int:
        return len(self.pitch_to_index) + 1  # index 0 is padding

    def encode(self, sequence: Sequence[int]) -> list[int]:
        return [self.pitch_to_index[pitch] for pitch in sequence]

    def decode(self, tokens: Sequence[int]) -> list[int]:
        return [self.index_to_pitch.get(token, REST_PITCH) for token in tokens]


def encode_sequences(sequences: Sequence, vocabulary: PitchVocabulary) -> list:
    return [tuple(vocabulary.encode(voice) for voice in voices) for voices in sequences]


def split_by_chorale(encoded: list, seed: int = 42) -> tuple[list, list, list]:
    """Reproduce the seeded 80/10/10 split before window construction."""
    shuffled = list(encoded)
    random.Random(seed).shuffle(shuffled)
    count = len(shuffled)
    train_end = int(0.8 * count)
    validation_end = int(0.9 * count)
    return (
        shuffled[:train_end],
        shuffled[train_end:validation_end],
        shuffled[validation_end:],
    )


class SopranoDataset(Dataset):
    def __init__(self, data: Sequence, sequence_length: int = 64):
        self.samples = []
        stride = sequence_length // 2
        for voices in data:
            soprano = voices[0]
            for start in range(0, len(soprano) - sequence_length - 1, stride):
                x = torch.tensor(soprano[start : start + sequence_length])
                y = torch.tensor(soprano[start + 1 : start + sequence_length + 1])
                self.samples.append((x.long(), y.long()))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]


class HarmonizationDataset(Dataset):
    def __init__(self, data: Sequence, sequence_length: int = 64):
        self.samples = []
        stride = sequence_length // 2
        for soprano, alto, tenor, bass in data:
            length = min(map(len, (soprano, alto, tenor, bass)))
            for start in range(0, length - sequence_length - 1, stride):
                stop = start + sequence_length
                position = torch.tensor([index % 8 for index in range(start, stop)])
                self.samples.append(
                    (
                        torch.tensor(soprano[start:stop]).long(),
                        position.long(),
                        torch.tensor(alto[start:stop]).long(),
                        torch.tensor(tenor[start:stop]).long(),
                        torch.tensor(bass[start:stop]).long(),
                    )
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]

