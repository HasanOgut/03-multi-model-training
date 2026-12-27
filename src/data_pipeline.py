from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA_DIR = Path("data/processed")
IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 2

# Hazır ImageNet ağırlıkları bu ortalama (mean) ve standart sapma (std) ile eğitildiği için
# giriş görüntülerini aynı ölçeğe getiriyoruz.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    # Train: Her turda görsele küçük rastgele değişiklikler (augmentation) uygular.
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # Val / Test: Rastgelelik yok; her ölçüm aynı sabit kırpmayla yapılır.
    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_transform, eval_transform


def create_dataloaders(
    data_dir: Path = DATA_DIR,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> tuple[dict[str, DataLoader], list[str]]:
    train_tf, eval_tf = get_transforms()

    split_configs = {
        "train": (train_tf, True),   # Eğitimde sıra her epoch karışır
        "val": (eval_tf, False),     # Doğrulamada sıra sabit
        "test": (eval_tf, False),    # Testte sıra sabit
    }

    loaders: dict[str, DataLoader] = {}
    class_names: list[str] = []
    use_pin_memory = torch.cuda.is_available()

    for split, (tf, should_shuffle) in split_configs.items():
        split_path = data_dir / split
        if not split_path.exists():
            raise FileNotFoundError(f"{split_path} bulunamadı.")

        ds = datasets.ImageFolder(root=split_path, transform=tf)
        if not class_names:
            class_names = ds.classes
            print("Sınıf -> ID eşleşmesi:", ds.class_to_idx)

        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=should_shuffle,
            num_workers=num_workers,
            pin_memory=use_pin_memory,
        )
        print(f"{split:5s} seti: {len(ds)} görsel | {len(loaders[split])} batch")

    return loaders, class_names


if __name__ == "__main__":
    loaders, classes = create_dataloaders()
    images, labels = next(iter(loaders["train"]))
    print("Örnek batch tensor şekli:", tuple(images.shape))
    print("Veri tipi (dtype):", images.dtype)
    print("Örnek etiketler:", labels.tolist())
    print(
        "Piksel aralığı (normalize sonrası):",
        round(images.min().item(), 2),
        "->",
        round(images.max().item(), 2),
    )
