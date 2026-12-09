"""Synthetic CPU infrastructure tests. The fixture is not the formal D2 loss."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from training import TokenDataset, TrainingConfig, collate, train


class TrainingTest(unittest.TestCase):
    def test_one_optimizer_step_and_validation_are_reproducible(self):
        rows = [{"input_ids": [1, 2, 3], "prompt_length": 2},
                {"input_ids": [1, 4], "prompt_length": 1}]
        batch = collate(rows, pad_token_id=0, device="cpu")
        self.assertEqual(batch.labels.tolist(), [[-100, -100, 3], [-100, 4, -100]])
        self.assertEqual(batch.attention_mask.tolist(), [[True, True, True], [True, True, False]])
        flags = []

        def dummy_loss(model, batch):
            flags.append((model.training, torch.is_grad_enabled()))
            return model(batch.input_ids)[batch.labels != -100].square().mean()

        def model_factory():
            return nn.Embedding(5, 2)

        config = TrainingConfig(seed=13, batch_size=2, epochs=1, learning_rate=0.1, pad_token_id=0)
        torch.manual_seed(config.seed)
        original = model_factory().weight.detach().clone()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("train", "validation"):
                (root / f"{name}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            weights = []
            for name in ("run-one", "run-two"):
                output = root / name
                history = train(model_factory=model_factory, loss=dummy_loss,
                                optimizer_factory=torch.optim.SGD, config=config,
                                train_path=root / "train.jsonl", validation_path=root / "validation.jsonl",
                                output=output)
                saved = torch.load(output / "epoch-1.pt", map_location="cpu", weights_only=True)
                self.assertEqual(saved["epoch"], 1)
                self.assertIn("optimizer", saved)
                self.assertEqual(json.loads((output / "metrics.jsonl").read_text()), history[0])
                self.assertEqual(json.loads((output / "config.json").read_text())["seed"], 13)
                weights.append(saved["model"]["weight"])
            self.assertFalse(torch.equal(original, weights[0]))
            self.assertTrue(torch.equal(weights[0], weights[1]))
        self.assertEqual(flags, [(True, True), (False, False)] * 2)

    def test_rejects_rows_without_response(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.jsonl"
            path.write_text('{"input_ids":[1,2],"prompt_length":2}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nonempty prompt and response"):
                TokenDataset(path)


if __name__ == "__main__":
    unittest.main()
