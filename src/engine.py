import time
import random
import torch

from .utils import save_checkpoint


def create_optimizer(
    model,
    name="adam",
    learning_rate=1e-3,
    weight_decay=0.0
):
    name = name.lower()

    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

    elif name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

    elif name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9,
            weight_decay=weight_decay
        )

    else:
        raise ValueError(f"Unsupported optimizer: {name}")


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    mixup_alpha=0.0
):
    model.train()

    total_loss = 0.0
    total_correct = 0.0
    total_samples = 0

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        batch_size = labels.size(0)
        use_mixup = mixup_alpha > 0 and batch_size > 1

        if use_mixup:
            # lam ~ Beta(alpha, alpha); mỗi batch dùng một lam
            lam = random.betavariate(mixup_alpha, mixup_alpha)
            perm = torch.randperm(batch_size, device=device)

            mixed = lam * features + (1.0 - lam) * features[perm]
            labels_b = labels[perm]

            logits = model(mixed)
            loss = (
                lam * criterion(logits, labels)
                + (1.0 - lam) * criterion(logits, labels_b)
            )
        else:
            logits = model(features)
            loss = criterion(logits, labels)

        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite training loss")

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_size

        predictions = logits.argmax(dim=1)
        correct_a = (predictions == labels).sum().item()

        if use_mixup:
            correct_b = (predictions == labels_b).sum().item()
            total_correct += lam * correct_a + (1.0 - lam) * correct_b
        else:
            total_correct += correct_a

        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Training DataLoader is empty")

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples
    }



@torch.no_grad()
def validate_one_epoch(
    model,
    loader,
    criterion,
    device
):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for features, labels in loader:
        # 1. Chuyển dữ liệu
        features = features.to(device)
        labels = labels.to(device)

        # 2. Forward
        logits = model(features)

        # 3. Tính loss
        loss = criterion(logits, labels)

        # 4. Tính metrics
        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = logits.argmax(dim=1)

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Validation DataLoader is empty")

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples
    }



def fit(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    epochs=30,
    device="cpu",
    checkpoint_path=None,
    scheduler=None,
    val_criterion=None,
    mixup_alpha=0.0
):
    if epochs <= 0:
        raise ValueError("epochs must be positive")

    device = torch.device(device)
    model = model.to(device)

    history = []

    best_val_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        start_time = time.perf_counter()

        # LR được sử dụng trong epoch hiện tại
        current_lr = optimizer.param_groups[0]["lr"]

        # 1. Training
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            mixup_alpha=mixup_alpha
        )

        # 2. Validation
        val_metrics = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=(
                val_criterion
                if val_criterion is not None
                else criterion
            ),
            device=device
        )

        # 3. Lưu best checkpoint theo Validation Loss
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch

            if checkpoint_path is not None:
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    metrics=val_metrics,
                    path=checkpoint_path
                )

        # 4. Cập nhật Learning Rate sau Validation
        if scheduler is not None:
            scheduler.step(val_metrics["loss"])

        # 5. Lưu lịch sử
        epoch_time = time.perf_counter() - start_time

        record = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "epoch_seconds": epoch_time
        }

        history.append(record)

        # 6. In kết quả
        print(
            f"Epoch [{epoch:03d}/{epochs:03d}] | "
            f"LR: {current_lr:.6f} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train Acc: {train_metrics['accuracy']:.2%} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.2%} | "
            f"Time: {epoch_time:.1f}s"
        )

    print(
        f"\nBest epoch: {best_epoch} | "
        f"Best Val Loss: {best_val_loss:.4f}"
    )

    return history
