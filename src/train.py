from pathlib import Path

from device import get_device
from load_data import load_data
from logger import get_logger
from model import Model
import torch
import torch.nn as nn

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output"
MODEL_PATH = OUTPUT_DIR / "model.pt"
STATE_PATH = OUTPUT_DIR / "train_state.pt"
log = get_logger()


def save_state(
    model: Model,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    epochs: int,
    batch_size: int,
    lr: float,
    history: list[dict],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
    }
    torch.save(state, STATE_PATH)
    torch.save(model.state_dict(), MODEL_PATH)


def load_state(
    model: Model,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, list[dict]]:
    if not STATE_PATH.is_file():
        return 0, []

    try:
        state = torch.load(STATE_PATH, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
    except (RuntimeError, KeyError) as exc:
        log.warning(f"could not resume checkpoint ({exc}); starting fresh")
        return 0, []

    history: list[dict] = state.get("history", [])
    start_epoch: int = int(state.get("epoch", 0))
    log.info(f"resumed from {STATE_PATH}  last_epoch={start_epoch}")
    return start_epoch, history


def train(
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 0.001,
    resume: bool = True,
) -> Model:
    device = get_device()
    model = Model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    start_epoch = 0
    history: list[dict] = []
    if resume:
        start_epoch, history = load_state(model, optimizer, device)

    if start_epoch >= epochs:
        log.info(f"already trained to epoch {start_epoch}/{epochs}, nothing to do")
        return model

    train_loader, test_loader = load_data(batch_size=batch_size)
    log.info(
        f"training on {device}  epochs={epochs}  "
        f"batch_size={batch_size}  lr={lr}  start_epoch={start_epoch + 1}"
    )
    log.info(
        f"train_loader  batches={len(train_loader)}  "
        f"samples={len(train_loader.dataset)}  "
        f"test_samples={len(test_loader.dataset)}"
    )

    for epoch in range(start_epoch + 1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            # Move batch onto the same device as the model (CPU RAM, or GPU VRAM if cuda).
            images = images.to(device=device, dtype=torch.float32)
            labels = labels.to(device=device, dtype=torch.long)

            if epoch == start_epoch + 1 and batch_idx == 0:
                log.info(
                    f"train_loader first batch  "
                    f"images={tuple(images.shape)}  labels={tuple(labels.shape)}  "
                    f"label_values={labels[:8].tolist()}"
                )

            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()  # calculate the gradient of the loss function with respect to the model parameters
            optimizer.step()  # update neural network parameters

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += images.size(0)

        train_loss = total_loss / total
        train_acc = correct / total
        test_acc = evaluate(model, test_loader, device)
        metrics = {
            "epoch": epoch,
            "loss": train_loss,
            "train_acc": train_acc,
            "test_acc": test_acc,
        }
        history.append(metrics)
        log.info(
            f"epoch {epoch}/{epochs}  "
            f"loss={train_loss:.4f}  train_acc={train_acc:.3f}  test_acc={test_acc:.3f}"
        )

        save_state(model, optimizer, epoch, epochs, batch_size, lr, history)
        log.info(f"saved train state to {STATE_PATH}")

    log.info(f"saved model to {MODEL_PATH}")
    return model


@torch.no_grad()
def evaluate(model: Model, loader, device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device=device, dtype=torch.float32)
        labels = labels.to(device=device, dtype=torch.long)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total if total else 0.0


if __name__ == "__main__":
    train()
