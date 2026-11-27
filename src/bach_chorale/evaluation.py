"""Evaluation metrics and transparent non-neural baselines."""

from __future__ import annotations

from collections import Counter
from math import log
from typing import Sequence

import numpy as np


def repeated_ngram_rate(tokens: Sequence[int], n: int) -> float:
    ngrams = [tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1)]
    return 0.0 if not ngrams else 1.0 - len(set(ngrams)) / len(ngrams)


def pitch_class_kl(reference: Sequence[int], generated: Sequence[int]) -> float:
    reference_counts = Counter(pitch % 12 for pitch in reference if pitch != 0)
    generated_counts = Counter(pitch % 12 for pitch in generated if pitch != 0)
    reference_distribution = np.array(
        [reference_counts.get(index, 1) for index in range(12)], dtype=float
    )
    generated_distribution = np.array(
        [generated_counts.get(index, 1) for index in range(12)], dtype=float
    )
    reference_distribution /= reference_distribution.sum()
    generated_distribution /= generated_distribution.sum()
    return float(
        np.sum(reference_distribution * np.log(reference_distribution / generated_distribution))
    )


def unigram_perplexity(train_tokens: Sequence[int], test_tokens: Sequence[int], vocabulary_size: int) -> float:
    frequencies = Counter(token for token in train_tokens if token != 0)
    total = sum(frequencies.values())
    negative_log_likelihood = -np.mean(
        [
            log((frequencies.get(token, 0) + 1) / (total + vocabulary_size))
            for token in test_tokens
            if token != 0
        ]
    )
    return float(np.exp(negative_log_likelihood))


def voice_crossing_rate(
    soprano: Sequence[int],
    alto: Sequence[int],
    tenor: Sequence[int],
    bass: Sequence[int],
) -> float:
    evaluated = 0
    crossings = 0
    for frame in zip(soprano, alto, tenor, bass):
        if 0 in frame:
            continue
        evaluated += 1
        if not frame[0] >= frame[1] >= frame[2] >= frame[3]:
            crossings += 1
    return crossings / evaluated if evaluated else 0.0


def build_majority_vote_table(training_data: Sequence) -> dict[int, tuple[int, int, int]]:
    counts: dict[int, dict[str, Counter]] = {}
    for soprano, alto, tenor, bass in training_data:
        for s, a, t, b in zip(soprano, alto, tenor, bass):
            row = counts.setdefault(s, {"alto": Counter(), "tenor": Counter(), "bass": Counter()})
            for voice, pitch in (("alto", a), ("tenor", t), ("bass", b)):
                if pitch != 0:
                    row[voice][pitch] += 1
    return {
        soprano: (
            voices["alto"].most_common(1)[0][0],
            voices["tenor"].most_common(1)[0][0],
            voices["bass"].most_common(1)[0][0],
        )
        for soprano, voices in counts.items()
        if all(voices[name] for name in ("alto", "tenor", "bass"))
    }

