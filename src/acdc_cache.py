"""Shared format for ACDC results on the Cityscapes evaluation grid."""

from pathlib import Path

from src.acdc import CROP_TOP, INPUT_HEIGHT, INPUT_WIDTH, SOURCE_HEIGHT, SOURCE_WIDTH
from src.dataset import IGNORE_INDEX, NUM_CLASSES

MODEL_NAMES = {"unet": "U-Net", "pspnet": "PSPNet", "deeplabv3plus": "DeepLabV3+", "segformer": "SegFormer-B2"}
CONDITION_NAMES = {"fog": "Туман", "night": "Ночь"}
VARIANTS = {
    "real": ("real",),
    "paired": ("reference", "synthetic_1", "synthetic_2", "synthetic_3", "real"),
}
PROTOCOL = "acdc_crop_top120_384x192_v1"
GRID_METADATA = {
    "protocol": PROTOCOL,
    "width": INPUT_WIDTH, "height": INPUT_HEIGHT,
    "source_width": SOURCE_WIDTH, "source_height": SOURCE_HEIGHT,
    "crop": {"top": CROP_TOP, "bottom": SOURCE_HEIGHT, "left": 0, "right": SOURCE_WIDTH},
    "ignore_index": IGNORE_INDEX, "num_classes": NUM_CLASSES,
    "rgb_interpolation": "linear", "mask_interpolation": "nearest",
    "prediction_dtype": "uint8",
}
FRAME_COLUMNS = (
    "model", "checkpoint_path", "checkpoint_epoch", "condition", "split", "frame_key",
    "image_id", "variant", "severity", "input_variant", "image_path", "mask_path",
    "image_member", "mask_member",
    "corruption", "corruption_parameters", "miou", "cache_path", "cache_member", "cache_index",
)


def prediction_archive(model: str, condition: str, variant: str) -> Path:
    return Path("predictions") / model / condition / f"{variant}.zip"
