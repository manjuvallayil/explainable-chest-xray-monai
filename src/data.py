"""MONAI-based data loading for the chest X-ray pneumonia dataset.

Expects the Kaggle "chest-xray-pneumonia" dataset extracted under
``data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg``.

Note: the dataset's own "val" folder has only 16 images, too small to be a
reliable validation set, so ``get_train_val_dataloaders`` carves a proper
stratified validation split out of "train" instead. The official "test"
split (624 images) is left untouched as the held-out evaluation set.
"""

from pathlib import Path

from monai.data import Dataset, PILReader
from monai.transforms import (
    Compose,
    EnsureChannelFirstD,
    LoadImageD,
    RandFlipD,
    RandRotate90D,
    ResizeD,
    ScaleIntensityD,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

CLASSES = ("NORMAL", "PNEUMONIA")
IMAGE_SIZE = (224, 224)

def _to_grayscale(image):
    return image.convert("L")


# This dataset mixes grayscale- and RGB-encoded JPEGs for the same modality
# (X-rays), which otherwise loads as an inconsistent channel count (1 vs 3)
# and breaks batch collation. Force everything to single-channel at load time.
# Must be a module-level function, not a lambda: DataLoader workers pickle it.
GRAYSCALE_READER = PILReader(converter=_to_grayscale)


def list_samples(split_dir: Path) -> list[dict]:
    """Build a list of {"image": path, "label": int} dicts for one split directory."""
    samples = []
    for label, class_name in enumerate(CLASSES):
        class_dir = split_dir / class_name
        for image_path in sorted(class_dir.glob("*.jpeg")):
            samples.append({"image": str(image_path), "label": label})
    return samples


def build_transforms(train: bool) -> Compose:
    steps = [
        LoadImageD(keys="image", image_only=True, reader=GRAYSCALE_READER),
        EnsureChannelFirstD(keys="image"),
        ResizeD(keys="image", spatial_size=IMAGE_SIZE),
        ScaleIntensityD(keys="image"),
    ]
    if train:
        steps += [
            RandRotate90D(keys="image", prob=0.5),
            RandFlipD(keys="image", prob=0.5, spatial_axis=1),
        ]
    return Compose(steps)


def get_dataloader(
    data_root: Path, split: str, batch_size: int = 16, num_workers: int = 0
) -> DataLoader:
    """split is "test" (or "val" if you specifically want the tiny official folder).

    num_workers defaults to 0: MONAI's MetaTensor doesn't play well with
    PyTorch's multiprocess DataLoader workers on macOS (shared-memory tensors
    that MetaTensor's metadata handling then tries to resize), causing an
    intermittent "Trying to resize storage that is not resizable" crash.
    Single-process loading is slower but reliable.
    """
    split_dir = data_root / "chest_xray" / split
    samples = list_samples(split_dir)
    transforms = build_transforms(train=False)
    dataset = Dataset(data=samples, transform=transforms)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def get_train_val_dataloaders(
    data_root: Path, batch_size: int = 16, num_workers: int = 0, val_fraction: float = 0.1
) -> tuple[DataLoader, DataLoader]:
    """Stratified train/val split carved out of the "train" folder (see module docstring)."""
    all_samples = list_samples(data_root / "chest_xray" / "train")
    labels = [s["label"] for s in all_samples]
    train_samples, val_samples = train_test_split(
        all_samples, test_size=val_fraction, stratify=labels, random_state=42
    )

    train_ds = Dataset(data=train_samples, transform=build_transforms(train=True))
    val_ds = Dataset(data=val_samples, transform=build_transforms(train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader
