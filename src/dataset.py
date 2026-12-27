
from pathlib import Path
import random
import shutil

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Required class order
EXPECTED_CLASSES = [
    "plastic",
    "paper_cardboard",
    "food_organic",
    "metal_glass",
    "general_nonrecyclable",
]

CLASS_TO_IDX = {
    name: index for index, name in enumerate(EXPECTED_CLASSES)
}


# Reproducibility
SEED = 42


def get_train_transform():
    """Data augmentation for training images."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def get_eval_transform():
    """Transform for validation and testing images."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def create_data_split(
    raw_dir,
    split_dir,
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=SEED,
    force_rebuild=False
):
    """
    Split the original dataset into train, val and test folders.

    Expected input:
        dataset/
            plastic/
            paper_cardboard/
            food_organic/
            metal_glass/
            general_nonrecyclable/
    """

    raw_dir = Path(raw_dir)
    split_dir = Path(split_dir)

    if not abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6:
        raise ValueError("Split ratios must add up to 1.0")

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {raw_dir}"
        )

    # Validate original class folders
    actual_classes = sorted(
        p.name for p in raw_dir.iterdir() if p.is_dir()
    )

    if set(actual_classes) != set(EXPECTED_CLASSES):
        raise ValueError(
            f"Dataset folders do not match expected classes.\n"
            f"Expected: {EXPECTED_CLASSES}\n"
            f"Found: {actual_classes}"
        )

    # Reuse existing split if available
    if split_dir.exists() and not force_rebuild:
        required = [
            split_dir / "train",
            split_dir / "val",
            split_dir / "test"
        ]

        if all(p.exists() for p in required):
            print(
                f"Existing split found at {split_dir}. "
                "Reusing it."
            )
            return

    if split_dir.exists() and force_rebuild:
        shutil.rmtree(split_dir)

    rng = random.Random(seed)

    for split in ["train", "val", "test"]:
        for class_name in EXPECTED_CLASSES:
            (split_dir / split / class_name).mkdir(
                parents=True,
                exist_ok=True
            )

    valid_extensions = {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp"
    }

    for class_name in EXPECTED_CLASSES:

        class_dir = raw_dir / class_name

        images = [
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in valid_extensions
        ]

        if len(images) < 3:
            raise ValueError(
                f"Class '{class_name}' needs at least 3 images. "
                f"Found {len(images)}."
            )

        rng.shuffle(images)

        total = len(images)
        train_count = int(total * train_ratio)
        val_count = int(total * val_ratio)

        # Ensure all three splits receive images
        train_count = max(1, train_count)
        val_count = max(1, val_count)

        if train_count + val_count >= total:
            train_count = total - 2
            val_count = 1

        train_images = images[:train_count]
        val_images = images[
            train_count:train_count + val_count
        ]
        test_images = images[train_count + val_count:]

        split_images = {
            "train": train_images,
            "val": val_images,
            "test": test_images
        }

        for split_name, image_list in split_images.items():

            destination = (
                split_dir / split_name / class_name
            )

            for image_path in image_list:
                shutil.copy2(
                    image_path,
                    destination / image_path.name
                )

        print(
            f"{class_name}: "
            f"Train={len(train_images)}, "
            f"Val={len(val_images)}, "
            f"Test={len(test_images)}"
        )

    print("\nDataset splitting completed successfully.")


def make_loaders(
    split_dir,
    batch_size=32,
    num_workers=0
):
    """
    Create PyTorch DataLoaders with consistent class mapping.
    """

    split_dir = Path(split_dir)

    train_dir = split_dir / "train"
    val_dir = split_dir / "val"
    test_dir = split_dir / "test"

    for folder in [train_dir, val_dir, test_dir]:
        if not folder.exists():
            raise FileNotFoundError(
                f"Split folder not found: {folder}"
            )

    train_transform = get_train_transform()
    eval_transform = get_eval_transform()

    # Load datasets
    train_ds = datasets.ImageFolder(
        str(train_dir),
        transform=train_transform
    )

    val_ds = datasets.ImageFolder(
        str(val_dir),
        transform=eval_transform
    )

    test_ds = datasets.ImageFolder(
        str(test_dir),
        transform=eval_transform
    )

    # Validate class folders and remap labels
    for ds in [train_ds, val_ds, test_ds]:

        if set(ds.classes) != set(EXPECTED_CLASSES):
            raise ValueError(
                f"Incorrect class folders in dataset.\n"
                f"Expected: {EXPECTED_CLASSES}\n"
                f"Found: {ds.classes}"
            )

        old_classes = ds.classes.copy()

        ds.samples = [
            (
                image_path,
                CLASS_TO_IDX[old_classes[old_label]]
            )
            for image_path, old_label in ds.samples
        ]

        ds.imgs = ds.samples
        ds.targets = [label for _, label in ds.samples]

        ds.classes = EXPECTED_CLASSES.copy()
        ds.class_to_idx = CLASS_TO_IDX.copy()

    # DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    print("\nClass mapping:")
    for name, index in CLASS_TO_IDX.items():
        print(f"{name}: {index}")

    print("\nDataset sizes:")
    print(f"Training:   {len(train_ds)}")
    print(f"Validation: {len(val_ds)}")
    print(f"Testing:    {len(test_ds)}")

    return (
        train_loader,
        val_loader,
        test_loader,
        EXPECTED_CLASSES,
        CLASS_TO_IDX
    )


def prepare_splits(raw_dir, split_dir, force_rebuild=False):
    """Prepare the dataset split used by the application entrypoint."""
    create_data_split(
        raw_dir,
        split_dir,
        force_rebuild=force_rebuild,
    )
