"""Shared checkpoint loading and official-validation inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.corruptions import (
    SUPPORTED_CORRUPTIONS,
    corruption_level,
    corruption_transform,
)
from src.dataset import CityscapesDataset, cityscapes_manifest_dataset
from src.experiment import RunPaths, load_run
from src.models import create_model
from src.utils import resolve_path, select_device


@dataclass
class InferenceRun:
    config: dict[str, Any]
    project_root: Path
    paths: RunPaths
    device: torch.device
    model: nn.Module
    checkpoint_epoch: int


def read_inference_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Best checkpoint не найден: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint не содержит model_state_dict: {path}")
    if "epoch" not in checkpoint:
        raise ValueError(f"Checkpoint не содержит epoch: {path}")
    return checkpoint


def restore_inference_model(
    checkpoint: dict[str, Any],
    model_settings: dict[str, Any],
    classes: int,
    device: torch.device,
) -> nn.Module:
    model = create_model(
        str(model_settings["name"]).lower(),
        classes=classes,
        settings={**model_settings, "encoder_weights": None},
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval()


def load_inference_run(config_path: str | Path) -> InferenceRun:
    """Load one run's best checkpoint exactly as evaluation does."""
    config, project_root, paths = load_run(config_path)
    device = select_device(str(config["training"].get("device", "auto")))
    checkpoint = read_inference_checkpoint(paths.best_checkpoint)
    model = restore_inference_model(
        checkpoint, config["model"], int(config["data"]["num_classes"]), device,
    )
    return InferenceRun(
        config=config,
        project_root=project_root,
        paths=paths,
        device=device,
        model=model,
        checkpoint_epoch=int(checkpoint["epoch"]),
    )


def build_official_val_dataset(
    run: InferenceRun,
    condition: str,
    severity: int | None,
) -> tuple[CityscapesDataset, dict[str, Any]]:
    """Build the same official-validation input used by evaluation."""
    allowed_conditions = {"clean", *SUPPORTED_CORRUPTIONS}
    if condition not in allowed_conditions:
        raise ValueError(
            f"condition должен быть одним из: {', '.join(sorted(allowed_conditions))}"
        )
    if condition == "clean" and severity is not None:
        raise ValueError("Clean не использует severity")
    if condition != "clean" and severity not in {1, 2, 3}:
        raise ValueError(f"Для {condition} выберите severity 1, 2 или 3")

    level: dict[str, Any] = {}
    image_corruption = None
    if condition != "clean":
        level = corruption_level(run.config, condition, int(severity))
        image_corruption = corruption_transform(condition, level)

    data = run.config["data"]
    dataset = cityscapes_manifest_dataset(
        dataset_root=resolve_path(data["root"], run.project_root),
        images_dir=data["official_val_images"],
        masks_dir=data["official_val_masks"],
        manifest_path=run.paths.metrics / "official_val_manifest.csv",
        split="val",
        width=int(data["image_width"]),
        height=int(data["image_height"]),
        image_corruption=image_corruption,
        expected_count=500,
    )
    return dataset, level


@torch.inference_mode()
def predict_logits(
    model: nn.Module, images: torch.Tensor, device: torch.device, use_amp: bool,
) -> torch.Tensor:
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Ожидался tensor BCHW, получено {tuple(images.shape)}")
    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=use_amp and device.type == "cuda",
    ):
        return model(images.to(device))


@torch.inference_mode()
def predict_masks(run: InferenceRun, images: torch.Tensor) -> torch.Tensor:
    """Return trainId predictions for a BCHW tensor."""
    logits = predict_logits(
        run.model, images, run.device, bool(run.config["training"].get("mixed_precision", True)),
    )
    return logits.argmax(dim=1).cpu()
