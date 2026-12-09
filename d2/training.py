"""Objective-neutral PyTorch training infrastructure."""

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset


class TokenDataset(Dataset):
    """Read JSONL rows with input_ids, prompt_length, and optional loss inputs."""

    def __init__(self, path: Path):
        self.rows = []
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                try:
                    row = json.loads(line)
                    ids, prompt = row["input_ids"], row["prompt_length"]
                    if (not isinstance(ids, list) or len(ids) < 2
                            or any(type(token) is not int or token < 0 for token in ids)
                            or type(prompt) is not int or not 1 <= prompt < len(ids)):
                        raise ValueError("expected nonnegative tokens and a nonempty prompt and response")
                except (TypeError, KeyError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
                self.rows.append(row)
        if not self.rows:
            raise ValueError(f"Empty dataset: {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


@dataclass
class Batch:
    input_ids: Tensor
    attention_mask: Tensor
    labels: Tensor
    rows: list[dict]


class Loss(Protocol):
    def __call__(self, model: nn.Module, batch: Batch) -> Tensor:
        """Return a differentiable scalar; the implementation owns alignment and reduction."""
        ...


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    batch_size: int
    epochs: int
    learning_rate: float
    pad_token_id: int
    device: str = "cpu"


def collate(rows: list[dict], pad_token_id: int, device: str) -> Batch:
    shape = (len(rows), max(len(row["input_ids"]) for row in rows))
    ids = torch.full(shape, pad_token_id, dtype=torch.long)
    mask = torch.zeros(shape, dtype=torch.bool)
    labels = torch.full_like(ids, -100)
    for i, row in enumerate(rows):
        tokens = torch.tensor(row["input_ids"], dtype=torch.long)
        end, start = tokens.numel(), row["prompt_length"]
        ids[i, :end] = tokens
        mask[i, :end] = True
        labels[i, start:end] = tokens[start:]
    return Batch(ids.to(device), mask.to(device), labels.to(device), rows)


def train(
    *,
    model_factory,
    loss: Loss,
    optimizer_factory,
    config: TrainingConfig,
    train_path: Path,
    validation_path: Path,
    output: Path,
) -> list[dict]:
    """Train with caller-supplied factories and loss; save one checkpoint per epoch."""
    if (config.batch_size < 1 or config.epochs < 1 or config.pad_token_id < 0
            or not math.isfinite(config.learning_rate) or config.learning_rate <= 0):
        raise ValueError("Expected positive batch size, epochs and learning rate, and a nonnegative pad token")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    shuffle = torch.Generator().manual_seed(config.seed)

    training = DataLoader(TokenDataset(train_path), batch_size=config.batch_size,
                          shuffle=True, generator=shuffle, collate_fn=list)
    validation = DataLoader(TokenDataset(validation_path), batch_size=config.batch_size,
                            collate_fn=list)
    model = model_factory().to(config.device)
    optimizer = optimizer_factory(model.parameters(), lr=config.learning_rate)
    output.mkdir()
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")

    def run_batches(loader, update):
        model.train(update)
        total = 0.0
        with torch.set_grad_enabled(update):
            for rows in loader:
                if update:
                    optimizer.zero_grad(set_to_none=True)
                value = loss(model, collate(rows, config.pad_token_id, config.device))
                if value.ndim != 0 or not torch.isfinite(value).item():
                    raise ValueError("Loss must return a finite scalar")
                if update:
                    value.backward()
                    optimizer.step()
                total += value.detach().item()
        return total / len(loader)

    history = []
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, config.epochs + 1):
            metrics = {"epoch": epoch, "train_mean_batch_loss": run_batches(training, True),
                       "validation_mean_batch_loss": run_batches(validation, False)}
            checkpoint = output / f"epoch-{epoch}.pt"
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "config": asdict(config),
                        "metrics": metrics}, temporary)
            temporary.replace(checkpoint)
            log.write(json.dumps(metrics) + "\n")
            log.flush()
            history.append(metrics)
    return history
