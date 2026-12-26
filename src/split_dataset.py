import hashlib
import random
import shutil
from pathlib import Path

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
CLASSES = ["person", "vehicle", "animal"]

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15  # Kalan 0.15 otomatik olarak test setine gider
SEED = 42
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def file_hash(path: Path) -> str:
    """Dosyanın SHA-256 parmak izini çıkarır; birebir kopyaları yakalamak için."""
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def main() -> None:
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Ham veri klasörü bulunamadı: {RAW_DIR}")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    rng = random.Random(SEED)
    seen_hashes: set[str] = set()
    skipped_duplicates = 0

    for cls in CLASSES:
        cls_dir = RAW_DIR / cls
        if not cls_dir.exists():
            print(f"[UYARI] Klasör yok, atlandı: {cls_dir}")
            continue

        candidates = sorted(
            p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS
        )

        unique_files: list[Path] = []
        for img_path in candidates:
            digest = file_hash(img_path)
            if digest in seen_hashes:
                skipped_duplicates += 1
                continue
            seen_hashes.add(digest)
            unique_files.append(img_path)

        if not unique_files:
            print(f"[UYARI] {cls} klasöründe geçerli görsel yok.")
            continue

        rng.shuffle(unique_files)

        n = len(unique_files)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)

        splits = {
            "train": unique_files[:n_train],
            "val": unique_files[n_train : n_train + n_val],
            "test": unique_files[n_train + n_val :],
        }

        for split_name, files in splits.items():
            dest_dir = OUT_DIR / split_name / cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src_path in files:
                shutil.copy2(src_path, dest_dir / src_path.name)

        print(
            f"{cls:8s} -> toplam: {n:4d} | "
            f"train: {len(splits['train']):4d} | "
            f"val: {len(splits['val']):4d} | "
            f"test: {len(splits['test']):4d}"
        )

    print(f"Atlanan birebir kopya sayısı: {skipped_duplicates}")


if __name__ == "__main__":
    main()
