from pathlib import Path

import torch
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)


@torch.inference_mode()
def predict(model, features, device="cpu"):
    """
    Predict labels for a batch of Log-Mel features.

    Input:
        features: [B, 1, n_mels, time_frames]

    Returns:
        predictions: [B]
        probabilities: [B, num_classes]
    """
    model.eval()

    features = features.to(device)

    logits = model(features)

    probabilities = torch.softmax(
        logits,
        dim=1
    )

    predictions = probabilities.argmax(dim=1)

    return (
        predictions.cpu(),
        probabilities.cpu()
    )


def compute_metrics(
    y_true,
    y_pred,
    num_classes=50
):
    """
    Compute classification metrics.
    """
    labels = list(range(num_classes))

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1)
    }


@torch.inference_mode()
def evaluate_model(
    model,
    loader,
    criterion,
    device="cpu",
    num_classes=50
):
    """
    Evaluate a model on an entire DataLoader.

    Returns:
        metrics: dictionary of evaluation metrics
        y_true: list of true labels
        y_pred: list of predicted labels
    """
    model.to(device)
    model.eval()

    total_loss = 0.0
    total_samples = 0

    y_true = []
    y_pred = []

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        # Forward
        logits = model(features)

        # Loss
        loss = criterion(logits, labels)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        # Predictions
        predictions = logits.argmax(dim=1)

        y_true.extend(labels.cpu().tolist())
        y_pred.extend(predictions.cpu().tolist())

    if total_samples == 0:
        raise ValueError("Evaluation DataLoader is empty")

    # Classification metrics
    metrics = compute_metrics(
        y_true,
        y_pred,
        num_classes=num_classes
    )

    metrics["loss"] = total_loss / total_samples
    metrics["num_samples"] = total_samples

    return metrics, y_true, y_pred


def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names,
    normalize=True,
    save_path=None
):
    """
    Plot a 50-class confusion matrix.
    """
    num_classes = len(class_names)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        normalize="true" if normalize else None
    )

    fig, ax = plt.subplots(figsize=(16, 14))

    im = ax.imshow(
        cm,
        cmap="Blues",
        aspect="auto"
    )

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))

    ax.set_xticklabels(
        class_names,
        rotation=90,
        fontsize=7
    )

    ax.set_yticklabels(
        class_names,
        fontsize=7
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("ESC-50 - Confusion Matrix")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(
            save_path,
            dpi=200,
            bbox_inches="tight"
        )

    return fig, cm


def plot_training_history(
    history,
    save_dir=None,
    prefix="cnn"
):
    """
    Plot training/validation loss and accuracy.

    history: DataFrame or list of dictionaries
    """
    df = pd.DataFrame(history)

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # 1. Loss
    fig_loss, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        df["epoch"],
        df["train_loss"],
        label="Train Loss"
    )

    ax.plot(
        df["epoch"],
        df["val_loss"],
        label="Validation Loss"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training and Validation Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    fig_loss.tight_layout()

    # 2. Accuracy
    fig_acc, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        df["epoch"],
        df["train_accuracy"] * 100,
        label="Train Accuracy"
    )

    ax.plot(
        df["epoch"],
        df["val_accuracy"] * 100,
        label="Validation Accuracy"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Training and Validation Accuracy")
    ax.legend()
    ax.grid(alpha=0.3)

    fig_acc.tight_layout()

    if save_dir is not None:
        fig_loss.savefig(
            save_dir / f"{prefix}_loss.png",
            dpi=200
        )

        fig_acc.savefig(
            save_dir / f"{prefix}_accuracy.png",
            dpi=200
        )

    return fig_loss, fig_acc
