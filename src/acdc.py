"""Discover the labelled ACDC frames and their published reference pairs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import albumentations as A
import numpy as np
import torch
from torch.utils.data import Dataset

from src.dataset import build_resize, normalization_transforms, read_mask, read_rgb_image, validate_mask


REAL_COUNTS = {"fog": {"train": 400, "val": 100}, "night": {"train": 400, "val": 106}}
REFERENCE_COUNTS = {"fog": {"train": 200, "val": 50}, "night": {"train": 200, "val": 53}}
INPUT_WIDTH = 384
INPUT_HEIGHT = 192
SOURCE_WIDTH = 1920
SOURCE_HEIGHT = 1080
CROP_TOP = 120

REFERENCE_MASK_SUFFIXES = (
    "_rgb_ref_anon_gt_labelTrainIds.png",
    "_rgb_ref_anon_labelTrainIds.png",
    "_gt_ref_labelTrainIds.png",
    "_ref_gt_labelTrainIds.png",
    "_ref_labelTrainIds.png",
    "_gt_labelTrainIds.png",
)


@dataclass(frozen=True)
class ACDCFrame:
    key: str
    condition: str
    split: str
    image: Path
    mask: Path

    @property
    def image_id(self) -> str:
        return Path(self.key).name


@dataclass(frozen=True)
class ACDCPair:
    adverse: ACDCFrame
    reference: ACDCFrame


def _index(directory: Path, suffixes: tuple[str, ...]) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Не найден каталог ACDC: {directory}")
    files = {}
    for path in sorted(directory.rglob("*.png")):
        suffix = next((suffix for suffix in suffixes if path.name.endswith(suffix)), None)
        if suffix is None:
            continue
        key = path.relative_to(directory).with_name(path.name.removesuffix(suffix)).as_posix()
        if key in files:
            raise ValueError(f"Два файла ACDC для {key}: {files[key]} и {path}")
        files[key] = path
    return files


def _require_files(
    expected: dict[str, Path], actual: dict[str, Path], description: str,
) -> None:
    missing = expected.keys() - actual.keys()
    if missing:
        sample = ", ".join(sorted(missing)[:3])
        raise ValueError(f"{description}: не найдено файлов для {len(missing)} кадров. Примеры: {sample}")


def _require_count(files: dict[str, Path], expected: int, description: str) -> None:
    if len(files) != expected:
        raise ValueError(f"{description}: ожидалось {expected}, найдено {len(files)}.")


def _adverse_files(root: Path, condition: str, split: str) -> tuple[dict[str, Path], dict[str, Path]]:
    images = _index(root / "rgb_anon" / condition / split, ("_rgb_anon.png",))
    masks = _index(root / "gt" / condition / split, ("_gt_labelTrainIds.png",))
    return images, masks


def _check_disjoint(train: dict[str, Path], validation: dict[str, Path], condition: str) -> None:
    overlap = train.keys() & validation.keys()
    if overlap:
        raise ValueError(f"Кадр ACDC {condition}/{min(overlap)} присутствует и в train, и в val.")


def discover_adverse_frames(root: Path) -> list[ACDCFrame]:
    """Keep the original train/val split and require the complete adverse sets."""
    frames = []
    for condition, splits in REAL_COUNTS.items():
        keys_by_split = {}
        for split, expected in splits.items():
            images, masks = _adverse_files(root, condition, split)
            _require_count(images, expected, f"Изображения ACDC {condition}/{split}")
            _require_files(images, masks, f"Маски labelTrainIds ACDC {condition}/{split}")
            _require_files(masks, images, f"Изображения для масок ACDC {condition}/{split}")
            frames.extend(
                ACDCFrame(key, condition, split, image, masks[key])
                for key, image in images.items()
            )
            keys_by_split[split] = images
        _check_disjoint(keys_by_split["train"], keys_by_split["val"], condition)
    return frames


def _reference_masks(root: Path, condition: str, split: str) -> dict[str, Path]:
    ref_split = f"{split}_ref"
    candidates = (
        root / "gt" / condition / ref_split,
        root / "gt_ref" / condition / ref_split,
        root / "gt_ref" / condition / split,
    )
    populated = [
        masks for directory in candidates if directory.is_dir()
        if (masks := _index(directory, REFERENCE_MASK_SUFFIXES))
    ]
    if len(populated) > 1:
        raise ValueError(f"Найдено несколько каталогов разметки ACDC-Reference для {condition}/{split}.")
    if not populated:
        raise FileNotFoundError(
            f"Маски labelTrainIds ACDC-Reference для {condition}/{split} не найдены. "
            f"Распакуйте аннотации дневных кадров расширенного релиза в {candidates[0]}."
        )
    return populated[0]


def discover_reference_pairs(acdc_root: Path, reference_root: Path) -> list[ACDCPair]:
    """Use the adverse recording/frame ID preserved in the official reference filename."""
    pairs = []
    for condition, splits in REFERENCE_COUNTS.items():
        keys_by_split = {}
        for split, expected in splits.items():
            masks = _reference_masks(reference_root, condition, split)
            _require_count(masks, expected, f"Размеченные пары ACDC-Reference {condition}/{split}")
            images = _index(
                reference_root / "rgb_anon" / condition / f"{split}_ref",
                ("_rgb_ref_anon.png",),
            )
            _require_files(masks, images, f"Дневные кадры ACDC-Reference {condition}/{split}")
            adverse_images, adverse_masks = _adverse_files(acdc_root, condition, split)
            _require_files(masks, adverse_images, f"Реальные кадры для пар ACDC {condition}/{split}")
            _require_files(masks, adverse_masks, f"Маски реальных кадров для пар ACDC {condition}/{split}")
            for key, mask in masks.items():
                reference = ACDCFrame(key, condition, split, images[key], mask)
                adverse = ACDCFrame(key, condition, split, adverse_images[key], adverse_masks[key])
                pairs.append(ACDCPair(adverse, reference))
            keys_by_split[split] = masks
        _check_disjoint(keys_by_split["train"], keys_by_split["val"], condition)
    return pairs


def prepare_acdc_input(
    frame: ACDCFrame,
    rgb: np.ndarray,
    mask: np.ndarray,
    resize: A.Resize,
    corruption: Callable[[np.ndarray, str], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop the same scene region from RGB and trainIds, then resize and apply synthesis."""
    if rgb.shape[:2] != mask.shape:
        raise ValueError(f"Размеры изображения и маски ACDC различаются: {frame.image}, {frame.mask}")
    if mask.shape != (SOURCE_HEIGHT, SOURCE_WIDTH):
        raise ValueError(f"Ожидался кадр ACDC {SOURCE_WIDTH}×{SOURCE_HEIGHT}: {frame.image}, shape={mask.shape}")
    resized = resize(image=rgb[CROP_TOP:], mask=mask[CROP_TOP:])
    rgb, mask = resized["image"], resized["mask"]
    validate_mask(mask, frame.mask)
    if corruption is not None:
        rgb = corruption(rgb, frame.image_id)
    return rgb, mask


class ACDCDataset(Dataset):
    """Use the cropped ACDC scene region on the Cityscapes evaluation grid."""

    def __init__(
        self,
        frames: list[ACDCFrame],
        corruption: Callable[[np.ndarray, str], np.ndarray] | None = None,
    ) -> None:
        self.frames = frames
        self.corruption = corruption
        self.resize = build_resize(INPUT_WIDTH, INPUT_HEIGHT)
        self.normalize = A.Compose(normalization_transforms())

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> dict:
        frame = self.frames[index]
        rgb, mask = prepare_acdc_input(
            frame, read_rgb_image(frame.image), read_mask(frame.mask, validate_values=False),
            self.resize, self.corruption,
        )
        return {
            "image": self.normalize(image=rgb)["image"],
            "target": torch.from_numpy(mask),
            "index": index,
        }
