#!/usr/bin/env python3
"""Run the complete generated-soprano to generated-chorale pipeline."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from bach_chorale.data import PitchVocabulary
from bach_chorale.models import HarmonizationLSTM, MelodyLSTM
from bach_chorale.rendering import four_voice_score, grid_to_part


def load_vocabulary(path: Path) -> PitchVocabulary:
    pitch_to_index = {int(k): int(v) for k, v in json.loads(path.read_text()).items()}
    return PitchVocabulary(pitch_to_index, {v: k for k, v in pitch_to_index.items()})


def sample_melody(model, start_token, length, temperature, top_k, device):
    generated = [start_token]
    x = torch.tensor([[start_token]], device=device)
    with torch.no_grad():
        _, state = model(x)
        for _ in range(length - 1):
            logits, state = model(torch.tensor([[generated[-1]]], device=device), state)
            values, indices = torch.topk(logits[0, 0] / temperature, top_k)
            probability = torch.softmax(values, dim=-1)
            sampled_index = torch.multinomial(probability, 1).item()
            generated.append(indices[sampled_index].item())
    return generated


def harmonize(model, soprano, device):
    source = torch.tensor([soprano], device=device)
    position = torch.tensor([[index % 8 for index in range(len(soprano))]], device=device)
    with torch.no_grad():
        predictions = model(source, position)
    return [prediction.argmax(-1).squeeze(0).tolist() for prediction in predictions]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output-dir", type=Path, default=Path("generated"))
    parser.add_argument("--length", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = load_vocabulary(args.checkpoint_dir / "vocabulary.json")

    melody = MelodyLSTM(vocabulary.size).to(device)
    melody.load_state_dict(torch.load(args.checkpoint_dir / "melody-lstm.pt", map_location=device))
    melody.eval()
    harmonizer = HarmonizationLSTM(vocabulary.size).to(device)
    harmonizer.load_state_dict(
        torch.load(args.checkpoint_dir / "harmonization-lstm.pt", map_location=device)
    )
    harmonizer.eval()

    non_padding_tokens = list(vocabulary.index_to_pitch)
    soprano_tokens = sample_melody(
        melody,
        random.choice(non_padding_tokens),
        args.length,
        args.temperature,
        args.top_k,
        device,
    )
    alto_tokens, tenor_tokens, bass_tokens = harmonize(harmonizer, soprano_tokens, device)
    voices = [vocabulary.decode(tokens) for tokens in (soprano_tokens, alto_tokens, tenor_tokens, bass_tokens)]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid_to_part(voices[0], "Generated Soprano").write(
        "midi", fp=args.output_dir / "generated-soprano.mid"
    )
    four_voice_score(*voices).write("midi", fp=args.output_dir / "generated-chorale.mid")
    (args.output_dir / "tokens.json").write_text(
        json.dumps(
            {name: tokens for name, tokens in zip(("soprano", "alto", "tenor", "bass"), voices)},
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
