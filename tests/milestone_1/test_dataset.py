"""Comprehensive automated tests for Team T01 Milestone 1 dataset pipeline."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
from PIL import Image

from src.common.data_contracts import validate_loader_batch, validate_storage_array
from src.milestone_1.data.class_mapping import load_class_mapping
from src.milestone_1.data.dataset import (
    CanonicalImageNetDataset,
    create_dataloader,
    load_canonical_arrays,
)
from src.milestone_1.data.plot_dataset import run_dataset_audit_plots
from src.milestone_1.data.prepare_subset import (
    ImagePreprocessingError,
    build_subset,
    get_class_files,
    match_official_test_images,
    preprocess_one_image,
)
from src.milestone_1.data.splits import load_all_splits, validate_splits


def _save_dummy_image(path: Path, mode: str, size: Tuple[int, int], color) -> None:
    img = Image.new(mode, size, color=color)
    if path.suffix.lower() in (".jpg", ".jpeg") and mode == "RGBA":
        img = img.convert("RGB")
    img.save(path)


def _make_fake_imagenet_tree(
    root: Path,
    *,
    train_per_class: int = 12,
    val_per_class: int = 4,
    include_corrupt: bool = True,
    include_excluded: bool = True,
) -> Tuple[Path, Path, Path, str]:
    mapping = load_class_mapping()
    train_root = root / "raw_train"
    val_root = root / "raw_val"
    train_root.mkdir(parents=True, exist_ok=True)
    val_root.mkdir(parents=True, exist_ok=True)

    excluded_name = f"{mapping.classes[0].wordnet_id}_000_excluded.JPEG"

    for spec in mapping.classes:
        cls_dir = train_root / spec.wordnet_id
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(train_per_class):
            fname = f"{spec.wordnet_id}_{i:04d}.JPEG"
            if i == 0:
                _save_dummy_image(cls_dir / fname, "L", (80, 120), 120 + spec.label * 10)
            elif i == 1:
                _save_dummy_image(cls_dir / fname, "CMYK", (140, 70), (20, 40, 60, 10))
            elif i == 2:
                _save_dummy_image(
                    cls_dir / f"{spec.wordnet_id}_{i:04d}.png",
                    "RGBA",
                    (90, 90),
                    (spec.label * 25, 100, 180, 255),
                )
            else:
                _save_dummy_image(
                    cls_dir / fname,
                    "RGB",
                    (100 + i, 80 + i),
                    (spec.label * 20, (i * 17) % 255, 150),
                )

    if include_corrupt:
        corrupt_path = train_root / mapping.classes[0].wordnet_id / "corrupt_broken.JPEG"
        corrupt_path.write_bytes(b"not-a-valid-jpeg-stream")

    if include_excluded:
        _save_dummy_image(
            train_root / mapping.classes[0].wordnet_id / excluded_name,
            "RGB",
            (64, 64),
            (10, 20, 30),
        )

    gt_csv = root / "LOC_val_solution.csv"
    with gt_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ImageId", "PredictionString"])
        img_counter = 1
        for spec in mapping.classes:
            for _ in range(val_per_class):
                stem = f"ILSVRC2012_val_{img_counter:08d}"
                _save_dummy_image(
                    val_root / f"{stem}.JPEG",
                    "RGB",
                    (96, 72),
                    (spec.label * 25, 50, 200),
                )
                writer.writerow([stem, f"{spec.wordnet_id} 10 10 50 50"])
                img_counter += 1
        stem = f"ILSVRC2012_val_{img_counter:08d}"
        _save_dummy_image(val_root / f"{stem}.JPEG", "RGB", (64, 64), (1, 2, 3))
        writer.writerow([stem, "n01440764 0 0 64 64"])

    return train_root, val_root, gt_csv, excluded_name


def test_class_mapping_fixed_team_t01_order() -> None:
    mapping = load_class_mapping()
    assert mapping.team == "T01"
    assert mapping.num_classes == 10

    expected = [
        (0, "n01871265", "tusker"),
        (1, "n02058221", "albatross"),
        (2, "n02109525", "Saint Bernard"),
        (3, "n02109961", "husky"),
        (4, "n02486410", "baboon"),
        (5, "n03485407", "hand-held computer"),
        (6, "n03854065", "organ"),
        (7, "n03956157", "planetarium"),
        (8, "n03958227", "plastic bag"),
        (9, "n13052670", "hen-of-the-woods"),
    ]
    for label, wnid, name in expected:
        assert mapping.get_label(wnid) == label
        assert mapping.get_wordnet_id(label) == wnid
        assert mapping.get_name(label) == name

    with pytest.raises(KeyError):
        mapping.get_label("n99999999")
    with pytest.raises(KeyError):
        mapping.get_wordnet_id(10)


def test_get_class_files_sorting_cap_and_missing_folder(tmp_path: Path) -> None:
    wnid = "n02058221"
    cls_dir = tmp_path / wnid
    cls_dir.mkdir()
    for name in ("c.JPEG", "a.JPEG", "b.JPEG", "d.JPEG"):
        _save_dummy_image(cls_dir / name, "RGB", (64, 64), (10, 20, 30))

    paths, label, excluded = get_class_files(
        tmp_path, wnid, max_images=2, excluded_filenames=["b.JPEG"]
    )
    assert label == 1
    assert [p.name for p in paths] == ["a.JPEG", "c.JPEG"]
    assert len(excluded) == 1 and excluded[0].filename == "b.JPEG"

    with pytest.raises(FileNotFoundError):
        get_class_files(tmp_path, "n01871265")


def test_preprocess_one_image_modes_shapes_and_corrupt(tmp_path: Path) -> None:
    cases = [
        ("rgb.jpg", "RGB", (120, 80), (100, 150, 200)),
        ("gray.png", "L", (90, 90), 180),
        ("cmyk.jpg", "CMYK", (100, 150), (10, 20, 30, 5)),
        ("rgba.png", "RGBA", (80, 100), (255, 100, 50, 128)),
        ("wide_banner.png", "RGB", (320, 32), (50, 100, 150)),
        ("tall_strip.png", "RGB", (24, 240), (150, 100, 50)),
    ]
    for fname, mode, sz, color in cases:
        p = tmp_path / fname
        _save_dummy_image(p, mode, sz, color)
        arr, meta = preprocess_one_image(p, size=64)
        assert arr.shape == (64, 64, 3)
        assert arr.dtype == np.uint8
        assert meta["original_width"] == sz[0]
        assert meta["original_height"] == sz[1]

    corrupt = tmp_path / "broken.jpg"
    corrupt.write_bytes(b"corrupted-bytes")
    with pytest.raises(ImagePreprocessingError):
        preprocess_one_image(corrupt, size=64)

    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    with pytest.raises(ImagePreprocessingError, match="empty_file"):
        preprocess_one_image(empty, size=64)


def test_match_official_test_images_strict_count_check(tmp_path: Path) -> None:
    _, val_root, gt_csv, _ = _make_fake_imagenet_tree(
        tmp_path, train_per_class=4, val_per_class=4, include_corrupt=False, include_excluded=False
    )
    with pytest.raises(ValueError, match="count mismatch"):
        match_official_test_images(
            val_root, gt_csv, expected_per_class=50, strict_counts=True
        )

    matched, counts, _ = match_official_test_images(
        val_root, gt_csv, expected_per_class=4, strict_counts=True
    )
    assert len(matched) == 40
    assert all(c == 4 for c in counts.values())


def test_end_to_end_build_reproducibility_splits_and_loader(tmp_path: Path) -> None:
    train_root, val_root, gt_csv, excluded_name = _make_fake_imagenet_tree(
        tmp_path, train_per_class=12, val_per_class=4, include_corrupt=True, include_excluded=True
    )

    out_1 = tmp_path / "processed_1"
    splits_1 = tmp_path / "splits_1"
    manifest_1 = build_subset(
        raw_train_root=train_root,
        raw_val_root=val_root,
        val_ground_truth_path=gt_csv,
        output_dir=out_1,
        splits_dir=splits_1,
        expected_test_images_per_class=4,
        strict_test_counts=True,
        split_seed=42,
        excluded_filenames=[excluded_name],
        verbose=False,
    )

    images_1, labels_1 = load_canonical_arrays(out_1)
    validate_storage_array(images_1, labels_1, check_size_limit=True)
    assert images_1.shape == (160, 64, 64, 3)
    assert images_1.dtype == np.uint8
    assert manifest_1["array"]["file_size_mb"] < 200.0

    with (out_1 / "rejected_files.csv").open("r", encoding="utf-8", newline="") as fh:
        rejected_rows = list(csv.DictReader(fh))
    rejected_names = {r["filename"] for r in rejected_rows}
    assert "corrupt_broken.JPEG" in rejected_names
    assert excluded_name in rejected_names

    with (out_1 / "sample_index.csv").open("r", encoding="utf-8", newline="") as fh:
        kept_names = {r["filename"] for r in csv.DictReader(fh)}
    assert "corrupt_broken.JPEG" not in kept_names
    assert excluded_name not in kept_names

    s1 = load_all_splits(splits_1)
    validate_splits(s1, labels=labels_1)
    assert len(s1["test"]) == 40
    assert len(s1["train"]) + len(s1["val"]) == 120
    assert np.all(np.isin(s1["train_10pct"], s1["train"]))

    out_2 = tmp_path / "processed_2"
    splits_2 = tmp_path / "splits_2"
    build_subset(
        raw_train_root=train_root,
        raw_val_root=val_root,
        val_ground_truth_path=gt_csv,
        output_dir=out_2,
        splits_dir=splits_2,
        expected_test_images_per_class=4,
        strict_test_counts=True,
        split_seed=42,
        excluded_filenames=[excluded_name],
        verbose=False,
    )
    images_2, labels_2 = load_canonical_arrays(out_2)
    s2 = load_all_splits(splits_2)
    assert np.array_equal(images_1, images_2)
    assert np.array_equal(labels_1, labels_2)
    for k in ("train", "train_10pct", "val", "test"):
        assert np.array_equal(s1[k], s2[k])

    for split_name in ("train", "train_10pct", "val", "test"):
        loader = create_dataloader(
            split=split_name,
            batch_size=4,
            processed_dir=out_1,
            splits_dir=splits_1,
            return_index=True,
            seed=42,
        )
        batch_imgs, batch_labels, batch_idx = next(iter(loader))
        validate_loader_batch(batch_imgs, batch_labels)
        assert batch_imgs.shape == (4, 3, 64, 64)
        assert batch_idx.shape == (4,)

    dummy_aug = lambda x: x.flip(-1)
    train_ds = CanonicalImageNetDataset(
        split="train", processed_dir=out_1, splits_dir=splits_1, transform=dummy_aug
    )
    assert len(train_ds) == len(s1["train"])

    with pytest.raises(ValueError, match="forbidden"):
        CanonicalImageNetDataset(
            split="val", processed_dir=out_1, splits_dir=splits_1, transform=dummy_aug
        )
    with pytest.raises(ValueError, match="forbidden"):
        create_dataloader(
            split="test", processed_dir=out_1, splits_dir=splits_1, transform=dummy_aug
        )

    outputs = run_dataset_audit_plots(
        processed_dir=out_1,
        splits_dir=splits_1,
        figures_dir=tmp_path / "figures",
        tables_dir=tmp_path / "tables",
        samples_per_class=3,
    )
    for out_path in outputs.values():
        assert out_path.is_file() and out_path.stat().st_size > 0
