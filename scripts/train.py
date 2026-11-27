#!/usr/bin/env python3
"""Train one or both LSTM systems used in the case study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from bach_chorale.data import (
    HarmonizationDataset,
    PitchVocabulary,
    SopranoDataset,
    encode_sequences,
    load_four_part_bach_chorales,
    scores_to_aligned_grids,
    seed_everything,
    split_by_chorale,
)
from bach_chorale.models import HarmonizationLSTM, MelodyLSTM


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_melody_epoch(model, loader, criterion, vocabulary_size, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = criterion(logits.reshape(-1, vocabulary_size), y.reshape(-1))
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item()
    return total / len(loader)


def run_harmonization_epoch(model, loader, criterion, vocabulary_size, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for soprano, position, alto, tenor, bass in loader:
            tensors = [value.to(device) for value in (soprano, position, alto, tenor, bass)]
            soprano, position, alto, tenor, bass = tensors
            predictions = model(soprano, position)
            loss = sum(
                criterion(logits.reshape(-1, vocabulary_size), target.reshape(-1))
                for logits, target in zip(predictions, (alto, tenor, bass), strict=True)
            )
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item()
    return total / len(loader)


def train(model, train_loader, validation_loader, run_epoch, config, output, device):
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = Adam(model.parameters(), lr=config["learning_rate"])
    scheduler = ReduceLROnPlateau(optimizer, patience=4, factor=0.5)
    best = float("inf")
    history = []
    for epoch in range(1, config["epochs"] + 1):
        training_loss = run_epoch(model, train_loader, criterion, model.vocabulary_size, device, optimizer)
        validation_loss = run_epoch(model, validation_loader, criterion, model.vocabulary_size, device)
        scheduler.step(validation_loss)
        history.append({"epoch": epoch, "train_loss": training_loss, "validation_loss": validation_loss})
        if validation_loss < best:
            best = validation_loss
            torch.save(model.state_dict(), output)
        print(f"epoch={epoch:02d} train={training_loss:.4f} validation={validation_loss:.4f}")
    return history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--task", choices=("melody", "harmonization", "all"), default="all")
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    grids = scores_to_aligned_grids(load_four_part_bach_chorales())
    vocabulary = PitchVocabulary.from_sequences(grids)
    encoded = encode_sequences(grids, vocabulary)
    train_data, validation_data, _ = split_by_chorale(encoded, config["seed"])
    (args.output_dir / "vocabulary.json").write_text(
        json.dumps({str(k): v for k, v in vocabulary.pitch_to_index.items()}, indent=2),
        encoding="utf-8",
    )

    batch_size = config["batch_size"]
    sequence_length = config["sequence_length"]
    histories = {}

    if args.task in ("melody", "all"):
        train_dataset = SopranoDataset(train_data, sequence_length)
        validation_dataset = SopranoDataset(validation_data, sequence_length)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        validation_loader = DataLoader(validation_dataset, batch_size=batch_size)
        model = MelodyLSTM(vocabulary.size).to(device)
        model.vocabulary_size = vocabulary.size
        histories["melody"] = train(
            model,
            train_loader,
            validation_loader,
            run_melody_epoch,
            config,
            args.output_dir / "melody-lstm.pt",
            device,
        )

    if args.task in ("harmonization", "all"):
        train_dataset = HarmonizationDataset(train_data, sequence_length)
        validation_dataset = HarmonizationDataset(validation_data, sequence_length)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        validation_loader = DataLoader(validation_dataset, batch_size=batch_size)
        model = HarmonizationLSTM(vocabulary.size).to(device)
        model.vocabulary_size = vocabulary.size
        histories["harmonization"] = train(
            model,
            train_loader,
            validation_loader,
            run_harmonization_epoch,
            config,
            args.output_dir / "harmonization-lstm.pt",
            device,
        )

    (args.output_dir / "training-history.json").write_text(
        json.dumps(histories, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
