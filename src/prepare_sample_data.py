import random
import shutil
from pathlib import Path

from torchvision.datasets import CIFAR100

RAW_DIR = Path("data/raw")
CACHE_DIR = Path("/tmp/cifar100_cache")
SAMPLES_PER_CLASS = 200  # Her ana sınıftan 200 görsel (toplam 600)
SEED = 42

# CIFAR-100 alt-sınıf isimlerini bizim 3 ana sınıfımıza eşliyoruz.
CLASS_MAP = {
    "person": ["baby", "boy", "girl", "man", "woman"],
    "vehicle": ["bicycle", "bus", "motorcycle", "pickup_truck", "train"],
    "animal": ["bear", "elephant", "fox", "rabbit", "wolf"],
}


def main() -> None:
    rng = random.Random(SEED)
    print("CIFAR-100 indiriliyor (~170 MB)...")
    ds = CIFAR100(root=CACHE_DIR, train=True, download=True)

    name_to_idx = ds.class_to_idx
    for target_cls, sub_names in CLASS_MAP.items():
        missing = [name for name in sub_names if name not in name_to_idx]
        if missing:
            raise ValueError(f"{target_cls} için bulunamayan alt-sınıflar: {missing}")

    # Her alt-sınıf ID'sine ait görsel indekslerini grupla
    buckets: dict[int, list[int]] = {}
    for idx, label in enumerate(ds.targets):
        buckets.setdefault(label, []).append(idx)

    for target_cls, sub_names in CLASS_MAP.items():
        out_dir = RAW_DIR / target_cls
        out_dir.mkdir(parents=True, exist_ok=True)

        # Eşit çeşitlilik için her alt-sınıftan 40'ar görsel (200 / 5 = 40)
        per_sub = SAMPLES_PER_CLASS // len(sub_names)
        saved = 0

        for sub_name in sub_names:
            indices = buckets[name_to_idx[sub_name]].copy()
            rng.shuffle(indices)

            for i, sample_idx in enumerate(indices[:per_sub]):
                img, _ = ds[sample_idx]
                img.save(out_dir / f"{sub_name}_{i:03d}.png")
                saved += 1

        print(f"{target_cls:8s} -> {saved} görsel kaydedildi ({out_dir})")

    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    print("Geçici indirme önbelleği temizlendi.")


if __name__ == "__main__":
    main()
