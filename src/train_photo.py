from __future__ import annotations

import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision import transforms


RANDOM_STATE = 42
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001
IMAGE_SIZE = 224


class PhotoDataset(Dataset):
    def __init__(self, records: pd.DataFrame, transform) -> None:
        self.records = records.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records.iloc[index]
        with Image.open(record["path"]) as image:
            image = image.convert("RGB")
            image = self.transform(image)
        return image, int(record["label"])


def set_seed() -> None:
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)


def collect_records(project_root: Path) -> tuple[pd.DataFrame, list[str]]:
    image_root = project_root / "images"
    category_names = sorted(
        path.name
        for path in image_root.iterdir()
        if path.is_dir() and path.name != "photos_real"
    )
    category_to_label = {name: index for index, name in enumerate(category_names)}
    records = []
    for category in category_names:
        for path in sorted((image_root / category).glob("*.jpg")):
            records.append(
                {
                    "path": path,
                    "category": category,
                    "label": category_to_label[category],
                }
            )
    return pd.DataFrame(records), category_names


def make_model(num_classes: int) -> nn.Module:
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    last_layer = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last_layer.in_features, num_classes)
    return model


def evaluate(model: nn.Module, loader: DataLoader, criterion, device: torch.device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def train_one_model(
    name: str,
    train_records: pd.DataFrame,
    validation_records: pd.DataFrame,
    test_records: pd.DataFrame,
    category_names: list[str],
    train_transform,
    evaluation_transform,
    model_path: Path | None,
) -> tuple[pd.DataFrame, float, float]:
    set_seed()
    start_time = time.perf_counter()
    train_loader = DataLoader(
        PhotoDataset(train_records, train_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        PhotoDataset(validation_records, evaluation_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        PhotoDataset(test_records, evaluation_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cpu")
    model = make_model(len(category_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=LEARNING_RATE,
    )

    history = []
    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_accuracy = correct / total
        validation_loss, validation_accuracy = evaluate(
            model, validation_loader, criterion, device
        )
        elapsed = time.perf_counter() - epoch_start
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "train_accuracy": train_accuracy,
                "validation_accuracy": validation_accuracy,
            }
        )
        print(
            f"{name} | Epoch {epoch:02d}/{EPOCHS} | "
            f"train loss={train_loss:.4f}, acc={train_accuracy:.4f} | "
            f"validation loss={validation_loss:.4f}, acc={validation_accuracy:.4f} | "
            f"time={elapsed:.2f}s"
        )

    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": category_names,
                "image_size": IMAGE_SIZE,
                "random_state": RANDOM_STATE,
            },
            model_path,
        )

    _, test_accuracy = evaluate(model, test_loader, criterion, device)
    return pd.DataFrame(history), test_accuracy, time.perf_counter() - start_time


def main() -> None:
    total_start_time = time.perf_counter()
    project_root = Path(__file__).resolve().parents[1]
    records, category_names = collect_records(project_root)
    labels = records["label"]

    train_records, temporary_records = train_test_split(
        records, test_size=0.30, random_state=RANDOM_STATE, stratify=labels
    )
    validation_records, test_records = train_test_split(
        temporary_records,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temporary_records["label"],
    )

    weights = MobileNet_V3_Small_Weights.DEFAULT
    evaluation_transform = weights.transforms()
    augmented_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=evaluation_transform.mean, std=evaluation_transform.std),
        ]
    )

    baseline_history, baseline_accuracy, baseline_time = train_one_model(
        "기존 모델",
        train_records,
        validation_records,
        test_records,
        category_names,
        evaluation_transform,
        evaluation_transform,
        None,
    )
    augmented_path = project_root / "models" / "photo_model_augmented.pt"
    augmented_history, augmented_accuracy, augmented_time = train_one_model(
        "증강 모델",
        train_records,
        validation_records,
        test_records,
        category_names,
        augmented_transform,
        evaluation_transform,
        augmented_path,
    )

    docs_path = project_root / "docs" / "learning_curve_comparison.png"
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(13, 4))
    for history, name in [(baseline_history, "existing"), (augmented_history, "augmented")]:
        axes[0].plot(history["epoch"], history["train_loss"], label=f"{name} train")
        axes[0].plot(history["epoch"], history["validation_loss"], linestyle="--", label=f"{name} validation")
        axes[1].plot(history["epoch"], history["train_accuracy"], label=f"{name} train")
        axes[1].plot(history["epoch"], history["validation_accuracy"], linestyle="--", label=f"{name} validation")
    axes[0].set_title("Loss comparison")
    axes[0].set_xlabel("Epoch")
    axes[1].set_title("Accuracy comparison")
    axes[1].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(docs_path, dpi=160)
    plt.close(figure)

    print(f"train/validation/test: {len(train_records)}/{len(validation_records)}/{len(test_records)}")
    print(f"augmented model saved: {augmented_path}")
    print(f"learning curve comparison saved: {docs_path}")
    print(f"test accuracy | existing={baseline_accuracy:.4f}, augmented={augmented_accuracy:.4f}")
    print(f"total model time | existing={baseline_time:.2f}s, augmented={augmented_time:.2f}s")
    print(f"total training time: {time.perf_counter() - total_start_time:.2f}s")
    print(
        f"numeric summary: test accuracy difference={augmented_accuracy - baseline_accuracy:+.4f}, "
        f"training time difference={augmented_time - baseline_time:+.2f}s"
    )


if __name__ == "__main__":
    main()
