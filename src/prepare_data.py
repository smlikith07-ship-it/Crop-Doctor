"""Audit PlantVillage raw classes and create a stratified 80/20 train/val split."""

import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

from sklearn.model_selection import train_test_split

from src.config import NUM_CLASSES, ROOT_DIR

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_color_root(raw_dir: Path) -> Path:
    """Locate the 38-class color image directory under data/raw."""
    candidates = [
        raw_dir / "color",
        raw_dir / "plantvillage dataset" / "color",
        raw_dir,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            subdirs = [p for p in candidate.iterdir() if p.is_dir()]
            if len(subdirs) == NUM_CLASSES:
                return candidate
    raise FileNotFoundError(
        f"Could not locate {NUM_CLASSES} class subdirectories under {raw_dir}."
    )


def collect_class_files(source_dir: Path) -> Dict[str, List[Path]]:
    """Collect sorted image file paths grouped by class directory name."""
    class_files: Dict[str, List[Path]] = {}
    for class_dir in sorted(p for p in source_dir.iterdir() if p.is_dir()):
        files = sorted(
            f for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        class_files[class_dir.name] = files
    return class_files


def print_audit_table(class_files: Dict[str, List[Path]]) -> int:
    """Print class-count audit table and return total image count."""
    print("\n=== PlantVillage Raw Class-Count Audit ===")
    print(f"{'Class Name':<52} {'Image Count':>11}")
    print("-" * 65)
    total = 0
    for cls_name, files in class_files.items():
        count = len(files)
        total += count
        print(f"{cls_name:<52} {count:>11,}")
    print("-" * 65)
    print(f"{'TOTAL (' + str(len(class_files)) + ' classes)':<52} {total:>11,}\n")
    return total


def create_stratified_split(
    class_files: Dict[str, List[Path]],
    train_dir: Path,
    val_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> List[Tuple[str, int, int, int]]:
    """Copy raw images into data/train and data/val with a stratified 80/20 split."""
    all_paths: List[Path] = []
    all_labels: List[str] = []
    for cls_name, files in class_files.items():
        all_paths.extend(files)
        all_labels.extend([cls_name] * len(files))

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        all_paths,
        all_labels,
        test_size=val_ratio,
        stratify=all_labels,
        random_state=seed,
    )

    for target_root in (train_dir, val_dir):
        if target_root.exists():
            shutil.rmtree(target_root)
        for cls_name in class_files:
            (target_root / cls_name).mkdir(parents=True, exist_ok=True)

    train_counts: Dict[str, int] = {cls_name: 0 for cls_name in class_files}
    val_counts: Dict[str, int] = {cls_name: 0 for cls_name in class_files}

    copy_tasks: List[Tuple[Path, Path]] = []
    for src_path, cls_name in zip(train_paths, train_labels):
        copy_tasks.append((src_path, train_dir / cls_name / src_path.name))
        train_counts[cls_name] += 1

    for src_path, cls_name in zip(val_paths, val_labels):
        copy_tasks.append((src_path, val_dir / cls_name / src_path.name))
        val_counts[cls_name] += 1

    def _copy_one(pair: Tuple[Path, Path]) -> None:
        shutil.copyfile(pair[0], pair[1])

    with ThreadPoolExecutor(max_workers=16) as executor:
        list(executor.map(_copy_one, copy_tasks))

    summary: List[Tuple[str, int, int, int]] = []
    for cls_name, files in class_files.items():
        summary.append(
            (cls_name, len(files), train_counts[cls_name], val_counts[cls_name])
        )
    return summary


def print_split_table(summary: List[Tuple[str, int, int, int]]) -> None:
    """Print per-class raw/train/val split counts and totals."""
    print("=== Stratified 80/20 Split Summary (seed=42) ===")
    print(f"{'Class Name':<52} {'Raw':>7} {'Train':>7} {'Val':>7}")
    print("-" * 76)
    tot_raw = tot_train = tot_val = 0
    for cls_name, raw_n, train_n, val_n in summary:
        tot_raw += raw_n
        tot_train += train_n
        tot_val += val_n
        print(f"{cls_name:<52} {raw_n:>7,} {train_n:>7,} {val_n:>7,}")
    print("-" * 76)
    print(f"{'TOTAL (' + str(len(summary)) + ' classes)':<52} {tot_raw:>7,} {tot_train:>7,} {tot_val:>7,}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit data/raw and create stratified 80/20 split.")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--train-dir", type=Path, default=ROOT_DIR / "data" / "train")
    parser.add_argument("--val-dir", type=Path, default=ROOT_DIR / "data" / "val")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source_dir = find_color_root(args.raw_dir)
    print(f"Using source class directory: {source_dir}")
    class_files = collect_class_files(source_dir)
    print_audit_table(class_files)

    summary = create_stratified_split(
        class_files=class_files,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print_split_table(summary)


if __name__ == "__main__":
    main()
