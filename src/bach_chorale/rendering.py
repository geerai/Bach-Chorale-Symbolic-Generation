"""Convert fixed-grid pitch sequences back to music21 scores."""

from __future__ import annotations

from typing import Sequence

from music21 import note, stream

from .data import QUANTIZE, VOICE_NAMES


def grid_to_part(pitches: Sequence[int], name: str, q: float = QUANTIZE):
    part = stream.Part()
    part.partName = name
    if not pitches:
        return part
    previous = pitches[0]
    duration_steps = 1
    for pitch in list(pitches[1:]) + [None]:
        if pitch == previous:
            duration_steps += 1
            continue
        duration = duration_steps * q
        event = (
            note.Rest(quarterLength=duration)
            if previous == 0
            else note.Note(previous, quarterLength=duration)
        )
        part.append(event)
        previous = pitch
        duration_steps = 1
    return part


def four_voice_score(soprano, alto, tenor, bass, q: float = QUANTIZE):
    score = stream.Score()
    for pitches, name in zip((soprano, alto, tenor, bass), VOICE_NAMES, strict=True):
        score.append(grid_to_part(pitches, name, q))
    return score

