import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
CLASS_NAMES = ("recyclable", "hazardous_waste", "kitchen_waste", "other_waste")


@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path
    boxes: Tuple[Tuple[float, ...], ...]
    sha256: str
    phash: int
    dhash: int
    normalized_pixels: np.ndarray

    @property
    def stem(self):
        return self.image.stem

    @property
    def class_counts(self):
        return Counter(int(box[0]) for box in self.boxes)


class DisjointSet:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            item, self.parent[item] = self.parent[item], root
        return root

    def union(self, left, right):
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def parse_args():
    parser = argparse.ArgumentParser(description="Deduplicate and leakage-safely split a YOLO detection dataset.")
    parser.add_argument("--source", type=Path, required=True, help="Directory containing raw/images and raw/labels.")
    parser.add_argument("--output", type=Path, default=Path("datasets/garbage_yolo_clean"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--phash-distance", type=int, default=8)
    parser.add_argument("--dhash-distance", type=int, default=8)
    parser.add_argument("--correlation", type=float, default=0.95)
    return parser.parse_args()


def dct_matrix(size):
    positions = np.arange(size)
    frequencies = np.arange(size)[:, None]
    matrix = np.cos(np.pi * (2 * positions + 1) * frequencies / (2 * size)) * math.sqrt(2 / size)
    matrix[0] = 1 / math.sqrt(size)
    return matrix


def bits_to_int(values):
    result = 0
    for value in values:
        result = (result << 1) | int(value)
    return result


def hamming_distance(left, right):
    return bin(left ^ right).count("1")


def image_fingerprints(path, dct):
    data = path.read_bytes()
    with Image.open(path) as image:
        gray = image.convert("L")
        pixels = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
        coefficients = dct @ pixels @ dct.T
        low_frequency = coefficients[:8, :8].flatten()
        phash = bits_to_int(low_frequency > np.median(low_frequency[1:]))

        dhash_pixels = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
        dhash = bits_to_int((dhash_pixels[:, :-1] > dhash_pixels[:, 1:]).flatten())

        normalized = np.asarray(gray.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32).flatten()
        normalized = (normalized - normalized.mean()) / (normalized.std() + 1e-6)
    return hashlib.sha256(data).hexdigest(), phash, dhash, normalized


def read_boxes(path):
    boxes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_number} must contain 5 columns")
        class_id = int(parts[0])
        coordinates = tuple(map(float, parts[1:]))
        if class_id not in range(len(CLASS_NAMES)):
            raise ValueError(f"{path}:{line_number} has invalid class {class_id}")
        x_center, y_center, width, height = coordinates
        if not 0 <= x_center <= 1 or not 0 <= y_center <= 1 or not 0 < width <= 1 or not 0 < height <= 1:
            raise ValueError(f"{path}:{line_number} has coordinates outside YOLO's normalized range")
        boxes.append((class_id, *coordinates))
    return tuple(boxes)


def load_samples(source):
    image_dir, label_dir = source / "images", source / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError("--source must contain images/ and labels/")

    dct = dct_matrix(32)
    samples = []
    for image_path in sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES):
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing label for {image_path.name}")
        sha256, phash, dhash, normalized = image_fingerprints(image_path, dct)
        samples.append(Sample(image_path, label_path, read_boxes(label_path), sha256, phash, dhash, normalized))
    if not samples:
        raise RuntimeError(f"No images found in {image_dir}")
    return samples


def representative_score(sample):
    return len(sample.boxes), sum(box[3] * box[4] for box in sample.boxes), sample.image.name


def remove_exact_duplicates(samples):
    by_hash = defaultdict(list)
    for sample in samples:
        by_hash[sample.sha256].append(sample)

    kept, removed = [], []
    for duplicates in by_hash.values():
        class_signatures = {tuple(sorted(sample.class_counts.items())) for sample in duplicates}
        if len(class_signatures) != 1:
            names = ", ".join(sample.image.name for sample in duplicates)
            raise ValueError(f"Exact duplicate images have conflicting classes: {names}")
        representative = max(duplicates, key=representative_score)
        kept.append(representative)
        for duplicate in duplicates:
            if duplicate is not representative:
                removed.append(
                    {
                        "kind": "exact_removed",
                        "kept": representative.image.name,
                        "removed": duplicate.image.name,
                        "labels_identical": representative.boxes == duplicate.boxes,
                        "phash_distance": 0,
                        "dhash_distance": 0,
                        "correlation": 1.0,
                    }
                )
    return sorted(kept, key=lambda sample: sample.image.name), removed


def group_near_duplicates(samples, phash_distance, dhash_distance, minimum_correlation):
    groups = DisjointSet(sample.stem for sample in samples)
    matches = []
    for index, left in enumerate(samples):
        for right in samples[index + 1 :]:
            phash_delta = hamming_distance(left.phash, right.phash)
            if phash_delta > phash_distance:
                continue
            dhash_delta = hamming_distance(left.dhash, right.dhash)
            if dhash_delta > dhash_distance:
                continue
            correlation = float(np.mean(left.normalized_pixels * right.normalized_pixels))
            if correlation < minimum_correlation:
                continue
            groups.union(left.stem, right.stem)
            matches.append(
                {
                    "kind": "near_grouped",
                    "kept": left.image.name,
                    "removed": right.image.name,
                    "labels_identical": left.boxes == right.boxes,
                    "phash_distance": phash_delta,
                    "dhash_distance": dhash_delta,
                    "correlation": round(correlation, 6),
                }
            )

    components = defaultdict(list)
    for sample in samples:
        components[groups.find(sample.stem)].append(sample)
    return list(components.values()), matches


def split_groups(groups, ratios, seed):
    split_names = tuple(ratios)
    total_images = sum(len(group) for group in groups)
    total_classes = Counter(box[0] for group in groups for sample in group for box in sample.boxes)
    raw_image_targets = {split: total_images * ratio for split, ratio in ratios.items()}
    image_targets = {split: math.floor(target) for split, target in raw_image_targets.items()}
    remaining_images = total_images - sum(image_targets.values())
    remainder_order = sorted(
        split_names, key=lambda split: raw_image_targets[split] - image_targets[split], reverse=True
    )
    for split in remainder_order[:remaining_images]:
        image_targets[split] += 1
    class_targets = {
        split: {class_id: total_classes[class_id] * ratio for class_id in range(len(CLASS_NAMES))}
        for split, ratio in ratios.items()
    }

    def assignment_score(assignments):
        score = 0.0
        for split in split_names:
            class_counts = Counter(box[0] for sample in assignments[split] for box in sample.boxes)
            for class_id in range(len(CLASS_NAMES)):
                target = class_targets[split][class_id]
                score += ((class_counts[class_id] - target) / max(target, 1)) ** 2
        return score

    best_score, best_assignments = math.inf, None
    for trial in range(256):
        random_generator = random.Random(seed + trial)
        ordered_groups = list(groups)
        random_generator.shuffle(ordered_groups)
        ordered_groups.sort(key=len, reverse=True)
        remaining = dict(image_targets)
        assignments = {split: [] for split in split_names}

        for group in ordered_groups:
            eligible_splits = [split for split in split_names if len(group) <= remaining[split]]
            if not eligible_splits:
                assignments = None
                break
            chosen_split = random_generator.choices(
                eligible_splits, weights=[remaining[split] for split in eligible_splits], k=1
            )[0]
            assignments[chosen_split].extend(group)
            remaining[chosen_split] -= len(group)

        if assignments is None or any(remaining.values()):
            continue
        score = assignment_score(assignments)
        if score < best_score:
            best_score, best_assignments = score, assignments

    if best_assignments is None:
        raise RuntimeError("Unable to satisfy exact image split sizes while keeping near-duplicate groups together")
    return best_assignments


def write_dataset(output, assignments, duplicate_rows, args):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    for split, samples in assignments.items():
        image_dir, label_dir = output / "images" / split, output / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for sample in sorted(samples, key=lambda item: item.image.name):
            shutil.copy2(sample.image, image_dir / sample.image.name)
            shutil.copy2(sample.label, label_dir / sample.label.name)

    manifest_dir = output / "manifests"
    manifest_dir.mkdir()
    for split, samples in assignments.items():
        manifest = "\n".join(
            f"images/{split}/{sample.image.name}" for sample in sorted(samples, key=lambda x: x.image.name)
        )
        (manifest_dir / f"{split}.txt").write_text(f"{manifest}\n", encoding="utf-8")

    with (output / "duplicates.csv").open("w", newline="", encoding="utf-8") as file:
        fieldnames = duplicate_rows[0].keys() if duplicate_rows else ("kind", "kept", "removed")
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(duplicate_rows)

    report = {
        "source": str(args.source.resolve()),
        "seed": args.seed,
        "ratios": {"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio},
        "thresholds": {
            "phash_distance": args.phash_distance,
            "dhash_distance": args.dhash_distance,
            "minimum_correlation": args.correlation,
        },
        "removed_exact_duplicates": sum(row["kind"] == "exact_removed" for row in duplicate_rows),
        "near_duplicate_links": sum(row["kind"] == "near_grouped" for row in duplicate_rows),
        "splits": {},
    }
    for split, samples in assignments.items():
        class_counts = Counter(box[0] for sample in samples for box in sample.boxes)
        report["splits"][split] = {
            "images": len(samples),
            "instances": sum(class_counts.values()),
            "classes": {CLASS_NAMES[class_id]: class_counts[class_id] for class_id in range(len(CLASS_NAMES))},
        }
    (output / "split_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    args = parse_args()
    ratios = {"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio}
    if any(ratio <= 0 for ratio in ratios.values()) or not math.isclose(sum(ratios.values()), 1.0):
        raise ValueError("Split ratios must be positive and sum to 1")

    samples = load_samples(args.source)
    samples, exact_rows = remove_exact_duplicates(samples)
    groups, near_rows = group_near_duplicates(
        samples, args.phash_distance, args.dhash_distance, args.correlation
    )
    assignments = split_groups(groups, ratios, args.seed)
    report = write_dataset(args.output, assignments, exact_rows + near_rows, args)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
