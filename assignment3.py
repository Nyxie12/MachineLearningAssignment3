from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import ResNet18_Weights, resnet18

DATASET = Path(__file__).resolve().parent / "DS_IDRID"
LABELS = {"0": 0, "3": 1, "4": 1}  # 0 = nonDR, 1 = DR


def load_split(split):
    samples = []
    for path in sorted((DATASET / split).glob("*.jpg")):
        grade = path.stem.rsplit("-", 1)[-1]
        if grade in LABELS:
            samples.append((path, LABELS[grade]))
    return samples


def extract_features(samples, backbone, preprocess, batch_size=32):
    feature_batches = []
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = []
            for path, _ in samples[start : start + batch_size]:
                with Image.open(path) as image:
                    batch.append(preprocess(image.convert("RGB")))

            feature_batches.append(backbone(torch.stack(batch)))

    labels = torch.tensor([label for _, label in samples])
    return torch.cat(feature_batches), labels


def train_classifier(train_data, feature_count, learning_rate, batch_size, epochs):
    torch.manual_seed(42)
    classifier = nn.Linear(feature_count, 2)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )

    classifier.train()
    for _ in range(epochs):
        for features, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(classifier(features), labels)
            loss.backward()
            optimizer.step()

    return classifier


def main():
    train_samples = load_split("Train")
    test_samples = load_split("Test")
    print("Train:", Counter(label for _, label in train_samples))
    print("Test: ", Counter(label for _, label in test_samples))

    weights = ResNet18_Weights.DEFAULT
    preprocess = weights.transforms()
    backbone = resnet18(weights=weights)
    backbone.fc = nn.Identity()
    backbone.eval()

    train_features, train_labels = extract_features(train_samples, backbone, preprocess)
    test_features, test_labels = extract_features(test_samples, backbone, preprocess)
    print("Train features:", tuple(train_features.shape))
    print("Test features: ", tuple(test_features.shape))

    train_data = TensorDataset(train_features, train_labels)
    experiments = [
        ("Baseline", 0.001, 16, 5),
        ("Higher learning rate", 0.003, 16, 5),
        ("Larger batch", 0.001, 32, 5),
        ("More epochs", 0.001, 16, 10),
    ]

    print("\nRun | LR | Batch | Epochs | Accuracy | Sensitivity | Specificity")
    for name, learning_rate, batch_size, epochs in experiments:
        classifier = train_classifier(
            train_data, train_features.shape[1], learning_rate, batch_size, epochs
        )
        classifier.eval()
        with torch.no_grad():
            predicted = classifier(test_features).argmax(dim=1)

        tn = ((test_labels == 0) & (predicted == 0)).sum().item()
        fp = ((test_labels == 0) & (predicted == 1)).sum().item()
        fn = ((test_labels == 1) & (predicted == 0)).sum().item()
        tp = ((test_labels == 1) & (predicted == 1)).sum().item()

        accuracy = (tp + tn) / len(test_labels)
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)

        print(
            f"{name} | {learning_rate:g} | {batch_size} | {epochs} | "
            f"{accuracy:.2%} | {sensitivity:.2%} | {specificity:.2%}"
        )
        print(
            "  Confusion matrix (rows actual, columns predicted; nonDR then DR): "
            f"[[{tn}, {fp}], [{fn}, {tp}]]"
        )


if __name__ == "__main__":
    main()
