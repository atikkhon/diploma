import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.corruptions import SUPPORTED_CORRUPTIONS, corruption_level
from src.models import create_model
from src.train import train_model
from src.utils import load_yaml, seed_everything


def test_segformer_baseline_config() -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"
    config = load_yaml(configs / "segformer_baseline.yaml")
    assert config["seed"] == 0
    assert config["run"]["kind"] == "baseline"
    assert "augmentation" not in config
    assert config["model"] == {
        "name": "segformer",
        "encoder_name": "mit_b2",
        "encoder_weights": "imagenet",
    }
    data = config["data"]
    assert (data["image_width"], data["image_height"]) == (384, 192)
    assert (data["num_classes"], data["ignore_index"]) == (19, 255)
    training = config["training"]
    assert (training["epochs"], training["batch_size"]) == (24, 8)
    assert (training["learning_rate"], training["weight_decay"]) == (0.0003, 0.0001)
    assert training["mixed_precision"]
    assert config["corruptions"] == load_yaml(configs / "corruptions.yaml")["corruptions"]
    for condition in SUPPORTED_CORRUPTIONS:
        for severity in (1, 2, 3):
            assert corruption_level(config, condition, severity)


def test_segformer_output_and_ignored_pixels() -> None:
    model = create_model("segformer", 19, {"encoder_weights": None})
    logits = model(torch.randn(1, 3, 192, 384))
    assert logits.shape == (1, 19, 192, 384)
    logits.retain_grad()
    targets = torch.zeros((1, 192, 384), dtype=torch.long)
    targets[:, 0] = 255
    loss = nn.CrossEntropyLoss(ignore_index=255)(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.count_nonzero(logits.grad[:, :, 0]) == 0
    assert torch.count_nonzero(logits.grad[:, :, 1:]) > 0
    for component in (model.encoder, model.segmentation_head):
        grad = next(component.parameters()).grad
        assert grad is not None and torch.isfinite(grad).all()


class StochasticSegmentation(nn.Module):
    """Exercise all CPU RNGs used by checkpointing in a small training run."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 19, kernel_size=1)
        self.dropout = nn.Dropout(p=0.25)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if self.training:
            image = self.dropout(image * random.random() + np.random.random())
        return self.conv(image)


@pytest.mark.parametrize("continue_in_new_run", [False, True])
def test_rng_resume_matches_uninterrupted_training(tmp_path: Path, continue_in_new_run: bool) -> None:
    samples = [{
        "image": torch.linspace(-1, 1, 48).reshape(3, 4, 4),
        "mask": (torch.arange(16) % 2).reshape(4, 4),
    }]
    loader = DataLoader(samples, batch_size=1)

    def train(
        directory: Path,
        epochs: int,
        checkpoint: Path | None = None,
        source_history: Path | None = None,
    ):
        model = StochasticSegmentation()
        return train_model(
            model,
            "segformer",
            loader,
            loader,
            torch.optim.AdamW(model.parameters(), lr=0.0003),
            nn.CrossEntropyLoss(ignore_index=255),
            torch.device("cpu"),
            epochs=epochs,
            checkpoint_dir=directory,
            history_path=directory / "history.csv",
            config={},
            resume_path=checkpoint,
            resume_history_path=source_history,
        )

    seed_everything(0)
    expected_history, expected_best, expected_last = train(tmp_path / "direct", 2)
    seed_everything(0)
    source = tmp_path / "source"
    _, first_best, first_last = train(source, 1)

    # Simulate fresh process RNGs and temporary model initialization.
    seed_everything(100)
    target = source
    source_history = None
    if continue_in_new_run:
        target = tmp_path / "continued"
        target.mkdir()
        shutil.copy2(first_best, target / "best.pt")
        source_history = source / "history.csv"
    history, best, last = train(target, 2, first_last, source_history)

    for expected, resumed in ((expected_best, best), (expected_last, last)):
        expected_state = torch.load(expected, weights_only=True)
        resumed_state = torch.load(resumed, weights_only=True)
        assert expected_state["epoch"] == resumed_state["epoch"]
        assert expected_state["best_miou"] == resumed_state["best_miou"]
        for key, tensor in expected_state["model_state_dict"].items():
            torch.testing.assert_close(tensor, resumed_state["model_state_dict"][key], rtol=0, atol=0)
    pd.testing.assert_frame_equal(
        history.drop(columns="epoch_seconds"),
        expected_history.drop(columns="epoch_seconds"),
        check_dtype=False,
    )
