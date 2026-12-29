from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.datasets import ImageFolder

from evaluate_test import instantiate_model

TEST_DIR = Path("data/processed/test")
MODELS_DIR = Path("models")
OUT_PATH = Path("data/test_bundle.npz")
MODEL_NAMES = ("resnet18", "mobilenet_v3_small", "efficientnet_b0")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def main() -> None:
    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Test directory not found: {TEST_DIR}")

    dataset = ImageFolder(root=str(TEST_DIR))
    class_names = dataset.classes
    crop_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])

    images_u8 = []
    labels = []
    for img_path, label in dataset.samples:
        with Image.open(img_path) as img:
            cropped = crop_tf(img.convert("RGB"))
            images_u8.append(np.asarray(cropped, dtype=np.uint8))
        labels.append(label)

    images_arr = np.stack(images_u8, axis=0)  # (N, 224, 224, 3)
    labels_arr = np.asarray(labels, dtype=np.int64)

    norm_imgs = (images_arr.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    batch_tensor = torch.from_numpy(np.transpose(norm_imgs, (0, 3, 1, 2))).contiguous()

    payload: dict[str, np.ndarray] = {
        "images_u8": images_arr,
        "labels": labels_arr,
        "class_names": np.asarray(class_names),
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
    }

    print(f"Classes: {class_names} | Images: {len(labels_arr)}")
    for name in MODEL_NAMES:
        ckpt_path = MODELS_DIR / f"{name}_best.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = instantiate_model(name, num_classes=len(class_names))
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        with torch.inference_mode():
            logits = model(batch_tensor).numpy().astype(np.float32)

        preds = np.argmax(logits, axis=1)
        correct = int((preds == labels_arr).sum())
        payload[f"pt_logits_{name}"] = logits
        print(
            f"  {name:18s} -> PyTorch reference acc: {correct}/{len(labels_arr)} "
            f"({correct / len(labels_arr) * 100:.1f}%)"
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, **payload)
    size_mb = OUT_PATH.stat().st_size / (1024 ** 2)
    print(f"\nSaved bundle: {OUT_PATH} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
