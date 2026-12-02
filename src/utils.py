import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def set_seed(seed=42):
    # thiết lập seed 
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    # đếm số lượng tham số có thể huấn luyện trong mô hình
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def save_checkpoint(
    model,
    optimizer,
    epoch,
    metrics,
    path
):
    # lưu trạng thái của mô hình và optimizer
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": metrics["loss"],
        "val_accuracy": metrics["accuracy"]
    }

    torch.save(checkpoint, path)


def save_history(history, path):
    # lưu lịch sử huấn luyện
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(history)
    df.to_csv(path, index=False)

    return df


def load_checkpoint(
    model,
    path,
    optimizer=None,
    device="cpu"
):
    """
    Load checkpoint into an existing model.

    Returns:
        checkpoint: dict
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)

    if optimizer is not None:
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    return checkpoint
