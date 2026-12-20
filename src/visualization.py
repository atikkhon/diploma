"""Build in-memory previews and reusable Cityscapes image components."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.dataset import IGNORE_INDEX, IMAGENET_MEAN, IMAGENET_STD
from src.metrics import CITYSCAPES_CLASS_NAMES


CITYSCAPES_COLORS = np.array(
    [
        [128, 64, 128],
        [244, 35, 232],
        [70, 70, 70],
        [102, 102, 156],
        [190, 153, 153],
        [153, 153, 153],
        [250, 170, 30],
        [220, 220, 0],
        [107, 142, 35],
        [152, 251, 152],
        [70, 130, 180],
        [220, 20, 60],
        [255, 0, 0],
        [0, 0, 142],
        [0, 0, 70],
        [0, 60, 100],
        [0, 80, 100],
        [0, 0, 230],
        [119, 11, 32],
    ],
    dtype=np.uint8,
)


def denormalize_image(image: torch.Tensor) -> np.ndarray:
    """Convert an ImageNet-normalized CHW tensor to an RGB image in 0..1."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(
            f"Ожидалось изображение CHW с 3 каналами, получено {tuple(image.shape)}"
        )
    array = image.detach().cpu().float().numpy().transpose(1, 2, 0)
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    return np.clip(array * std + mean, 0.0, 1.0)


def colorize_mask(mask: torch.Tensor | np.ndarray) -> np.ndarray:
    """Map Cityscapes trainId 0..18 to colors; show ignore_index as black."""
    if isinstance(mask, torch.Tensor):
        array = mask.detach().cpu().numpy()
    else:
        array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"Ожидалась двумерная маска, получено {array.shape}")
    invalid = np.setdiff1d(
        np.unique(array), np.array([*range(len(CITYSCAPES_COLORS)), IGNORE_INDEX])
    )
    if invalid.size:
        raise ValueError(
            "Маска содержит недопустимые trainId: "
            + ", ".join(map(str, invalid[:10].tolist()))
        )
    colored = np.zeros((*array.shape, 3), dtype=np.uint8)
    valid = (array >= 0) & (array < len(CITYSCAPES_COLORS))
    colored[valid] = CITYSCAPES_COLORS[array[valid].astype(np.int64)]
    return colored


PREDICTION_OVERLAY_ALPHA = 0.42


def segmentation_components(
    image: torch.Tensor,
    ground_truth: torch.Tensor,
    prediction: torch.Tensor,
) -> dict[str, np.ndarray]:
    """Return exact RGB, trainId masks, color masks and prediction overlay."""
    return rgb_segmentation_components(
        denormalize_image(image),
        ground_truth.detach().cpu().numpy(),
        prediction.detach().cpu().numpy(),
    )


def rgb_segmentation_components(
    rgb: np.ndarray, target: np.ndarray, predicted: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build export components from an RGB image in 0..1 at mask resolution."""
    if target.shape != predicted.shape or target.shape != rgb.shape[:2]:
        raise ValueError(
            "Размеры изображения, ground truth и prediction не совпадают: "
            f"{rgb.shape[:2]}, {target.shape}, {predicted.shape}"
        )
    ground_truth_color = colorize_mask(target)
    prediction_color = colorize_mask(predicted)
    overlay = (
        (1.0 - PREDICTION_OVERLAY_ALPHA) * rgb
        + PREDICTION_OVERLAY_ALPHA
        * (prediction_color.astype(np.float32) / 255.0)
    )
    return {
        "input": np.rint(rgb * 255.0).clip(0, 255).astype(np.uint8),
        "ground_truth_trainid": target.astype(np.uint8),
        "prediction_trainid": predicted.astype(np.uint8),
        "ground_truth_color": ground_truth_color,
        "prediction_color": prediction_color,
        "overlay": np.rint(overlay * 255.0).clip(0, 255).astype(np.uint8),
    }


def create_segmentation_preview(
    image: torch.Tensor,
    ground_truth: torch.Tensor,
    prediction: torch.Tensor,
    image_id: str,
) -> plt.Figure:
    """Build the four-panel preview in memory without writing a file."""
    components = segmentation_components(image, ground_truth, prediction)

    figure, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    panels = [
        components["input"],
        components["ground_truth_color"],
        components["prediction_color"],
        components["overlay"],
    ]
    titles = ["Исходное изображение", "Ground truth", "Prediction", "Наложение"]
    for axis, panel, title in zip(axes, panels, titles):
        axis.imshow(panel)
        axis.set_title(title)
        axis.axis("off")
    figure.suptitle(str(image_id), fontsize=10)
    return figure


def _prepare_history(history: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(history, pd.DataFrame):
        frame = history.copy()
    else:
        path = Path(history).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Training history CSV не найден: {path}")
        frame = pd.read_csv(path)
    if "epoch" not in frame.columns:
        raise ValueError("В training_history.csv нет столбца epoch")
    return frame.sort_values("epoch").reset_index(drop=True)


def create_training_curve_figures(
    history: str | Path | pd.DataFrame,
) -> list[plt.Figure]:
    """Build loss, mIoU and per-class IoU figures without writing PNG files."""
    frame = _prepare_history(history)
    epoch = frame["epoch"].astype(float)
    figures: list[plt.Figure] = []

    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    if "train_loss" in frame.columns:
        axis.plot(epoch, frame["train_loss"], marker="o", linewidth=2, label="train_loss")
    if "dev_loss" in frame.columns:
        axis.plot(epoch, frame["dev_loss"], marker="o", linewidth=2, label="dev_loss")
    axis.set_title("Training and dev loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.grid(alpha=0.3)
    axis.legend()
    figures.append(figure)

    if "dev_miou" not in frame.columns:
        raise ValueError("В training_history.csv нет столбца dev_miou")
    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    axis.plot(epoch, frame["dev_miou"], marker="o", linewidth=2, color="#1f77b4")
    axis.set_title("Dev mIoU")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("mIoU")
    axis.set_ylim(0.0, 1.0)
    axis.grid(alpha=0.3)
    figures.append(figure)

    figure, axis = plt.subplots(figsize=(18, 10), constrained_layout=True)
    for class_name in CITYSCAPES_CLASS_NAMES:
        column = f"dev_iou_{class_name}"
        if column in frame.columns:
            axis.plot(epoch, frame[column], linewidth=1.5, label=class_name)
    if not axis.lines:
        raise ValueError("В training_history.csv нет dev_iou_* столбцов")
    axis.set_title("Dev per-class IoU")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("IoU")
    axis.set_ylim(0.0, 1.0)
    axis.grid(alpha=0.3)
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    figures.append(figure)

    return figures
