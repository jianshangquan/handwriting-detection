from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
import torch

from device import get_device
from load_data import CLASSES, class_display_name, eval_transform
from model import Model

MODEL_PATH = Path(__file__).resolve().parents[1] / "output" / "model.pt"


@torch.no_grad()
def predict(image_path: Path, model_path: Path = MODEL_PATH) -> str:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run `make train-fresh` first."
        )
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    device = get_device()
    model = Model().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    image = Image.open(image_path).convert("RGB")
    tensor = eval_transform(image).unsqueeze(0).to(device)
    class_idx = int(model(tensor).argmax(dim=1).item())
    return class_display_name(CLASSES[class_idx])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict digit/letter (62 classes) from an image."
    )
    parser.add_argument("input", type=Path, help="Path to input image file")
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help="Path to trained model (default: output/model.pt)",
    )
    args = parser.parse_args()

    print(predict(args.input, args.model))


if __name__ == "__main__":
    main()
