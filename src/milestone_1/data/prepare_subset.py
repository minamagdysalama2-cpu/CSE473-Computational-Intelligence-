"""Reproducible ImageNet-1k (ILSVRC-2012) Team T01 64x64 subset builder."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError

from src.common.data_contracts.contracts import (
    IMAGE_SIZE,
    MAX_ARRAY_SIZE_BYTES,
    RejectedFileRecord,
    SampleRecord,
    validate_storage_array,
)
from src.common.utilities.config import apply_env_path_overrides, load_yaml_config
from src.common.utilities.hashing import compute_sha256
from src.common.utilities.paths import PathLike, ensure_dir, resolve_path
from src.milestone_1.data.class_mapping import ClassMapping, load_class_mapping
from src.milestone_1.data.splits import create_stratified_splits, save_splits

ImageFile.LOAD_TRUNCATED_IMAGES = False

VALID_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpeg", ".jpg", ".png", ".bmp", ".webp", ".tif", ".tiff")

_RESAMPLING_MAP = {
    "bicubic": Image.Resampling.BICUBIC,
    "bilinear": Image.Resampling.BILINEAR,
    "lanczos": Image.Resampling.LANCZOS,
    "nearest": Image.Resampling.NEAREST,
}


class ImagePreprocessingError(RuntimeError):
    """Raised when an image file is corrupt, unreadable, or invalid."""


def get_class_files(
    raw_root: PathLike,
    wordnet_id: str,
    *,
    class_mapping: Optional[ClassMapping] = None,
    max_images: Optional[int] = 1300,
    excluded_filenames: Optional[Iterable[str]] = None,
) -> Tuple[List[Path], int, List[RejectedFileRecord]]:
    """Discover and deterministically sort image files for one assigned WordNet class folder."""
    mapping = class_mapping or load_class_mapping()
    label = mapping.get_label(wordnet_id)

    root = Path(raw_root)
    class_dir = root / wordnet_id
    if not class_dir.is_dir():
        raise FileNotFoundError(
            f"Required class folder missing for {wordnet_id} ({mapping.get_name(label)}): {class_dir}"
        )

    excluded_set = {Path(name).name for name in (excluded_filenames or ())}
    candidates = sorted(
        (
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name,
    )

    if not candidates:
        raise ValueError(f"No valid image files found in class folder: {class_dir}")

    kept: List[Path] = []
    excluded_records: List[RejectedFileRecord] = []
    for path in candidates:
        if path.name in excluded_set:
            excluded_records.append(
                RejectedFileRecord(
                    filename=path.name,
                    wordnet_id=wordnet_id,
                    label=label,
                    source_split="train_pool",
                    reason="excluded_by_config",
                )
            )
            continue
        kept.append(path)

    if max_images is not None and max_images > 0 and len(kept) > max_images:
        kept = kept[:max_images]

    return kept, label, excluded_records


def discover_all_train_files(
    raw_train_root: PathLike,
    *,
    class_mapping: Optional[ClassMapping] = None,
    max_images_per_class: int = 1300,
    excluded_filenames: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, Tuple[List[Path], int]], List[RejectedFileRecord]]:
    """Discover training files for all ten assigned Team T01 classes."""
    mapping = class_mapping or load_class_mapping()
    discovered: Dict[str, Tuple[List[Path], int]] = {}
    excluded_all: List[RejectedFileRecord] = []

    for spec in mapping.classes:
        paths, label, excluded = get_class_files(
            raw_train_root,
            spec.wordnet_id,
            class_mapping=mapping,
            max_images=max_images_per_class,
            excluded_filenames=excluded_filenames,
        )
        discovered[spec.wordnet_id] = (paths, label)
        excluded_all.extend(excluded)

    return discovered, excluded_all


def preprocess_one_image(
    path: PathLike,
    *,
    size: int = IMAGE_SIZE,
    method: str = "aspect_preserving_center_crop",
    resampling: str = "bicubic",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Safely open an image, convert any mode to RGB, resize/crop to (size, size, 3) uint8."""
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    resampling_key = resampling.lower()
    if resampling_key not in _RESAMPLING_MAP:
        raise ValueError(
            f"Unsupported resampling filter {resampling!r}; choose from {tuple(_RESAMPLING_MAP)}."
        )
    resample_filter = _RESAMPLING_MAP[resampling_key]

    file_path = Path(path)
    if not file_path.is_file():
        raise ImagePreprocessingError(f"file_not_found: {file_path}")
    if file_path.stat().st_size == 0:
        raise ImagePreprocessingError("empty_file")

    try:
        with Image.open(file_path) as img:
            img.load()
            original_mode = str(img.mode)
            original_width, original_height = img.size
            if original_width <= 0 or original_height <= 0:
                raise ImagePreprocessingError(
                    f"invalid_dimensions: {original_width}x{original_height}"
                )

            try:
                img = ImageOps.exif_transpose(img)
            except Exception:
                pass

            if img.mode != "RGB":
                img = img.convert("RGB")

            if method == "aspect_preserving_center_crop":
                processed = ImageOps.fit(
                    img,
                    (size, size),
                    method=resample_filter,
                    centering=(0.5, 0.5),
                )
            elif method == "direct_resize":
                processed = img.resize((size, size), resample=resample_filter)
            else:
                raise ValueError(
                    f"Unsupported preprocessing method {method!r}. "
                    "Use 'aspect_preserving_center_crop' or 'direct_resize'."
                )

            arr = np.asarray(processed, dtype=np.uint8)
    except ImagePreprocessingError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImagePreprocessingError(f"{type(exc).__name__}: {exc}") from exc

    if arr.shape != (size, size, 3) or arr.dtype != np.uint8:
        raise ImagePreprocessingError(
            f"unexpected_output_array: shape={arr.shape}, dtype={arr.dtype}"
        )

    meta = {
        "original_mode": original_mode,
        "original_width": int(original_width),
        "original_height": int(original_height),
    }
    return arr, meta


def _find_val_image_file(val_root: Path, image_stem_or_name: str, wordnet_id: str) -> Optional[Path]:
    direct = val_root / image_stem_or_name
    if direct.is_file():
        return direct

    wnid_direct = val_root / wordnet_id / image_stem_or_name
    if wnid_direct.is_file():
        return wnid_direct

    stem = Path(image_stem_or_name).stem
    for ext in (".JPEG", ".jpeg", ".JPG", ".jpg", ".PNG", ".png"):
        candidate = val_root / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
        wnid_candidate = val_root / wordnet_id / f"{stem}{ext}"
        if wnid_candidate.is_file():
            return wnid_candidate
    return None


def _load_synset_id_to_wnid(synset_map_path: PathLike) -> Dict[int, str]:
    path = Path(synset_map_path)
    if not path.is_file():
        raise FileNotFoundError(f"Synset map file not found: {path}")

    suffix = path.suffix.lower()
    mapping: Dict[int, str] = {}
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        for k, v in raw.items():
            mapping[int(k)] = str(v).strip()
        return mapping

    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            for row in reader:
                if not row or len(row) < 2:
                    continue
                if row[0].strip().isdigit():
                    mapping[int(row[0].strip())] = row[1].strip()
        return mapping

    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0].isdigit() and len(parts) >= 2:
                mapping[int(parts[0])] = parts[1]
            elif parts[0].startswith("n"):
                mapping[line_no] = parts[0]
    return mapping


def _detect_gt_format(ground_truth_path: Optional[Path], val_root: Path) -> str:
    if ground_truth_path is None or not ground_truth_path.exists():
        if any((val_root / d.name).is_dir() and d.name.startswith("n") for d in val_root.iterdir()):
            return "wnid_folders"
        raise FileNotFoundError(
            f"Validation ground-truth file not found ({ground_truth_path}) and {val_root} "
            "does not contain WordNet class folders."
        )

    suffix = ground_truth_path.suffix.lower()
    if suffix == ".csv":
        with ground_truth_path.open("r", encoding="utf-8-sig") as fh:
            header = fh.readline().strip().lower()
        if "predictionstring" in header:
            return "kaggle_csv"
        return "wnid_csv"

    with ground_truth_path.open("r", encoding="utf-8") as fh:
        first_line = ""
        for line in fh:
            if line.strip():
                first_line = line.strip()
                break
    tokens = first_line.split()
    if len(tokens) == 1 and tokens[0].isdigit():
        return "ilsvrc_id_txt"
    return "wnid_txt"


def match_official_test_images(
    raw_val_root: PathLike,
    ground_truth_path: Optional[PathLike],
    *,
    class_mapping: Optional[ClassMapping] = None,
    gt_format: str = "auto",
    synset_map_path: Optional[PathLike] = None,
    expected_per_class: int = 50,
    strict_counts: bool = True,
    excluded_filenames: Optional[Iterable[str]] = None,
) -> Tuple[List[Tuple[Path, str, int]], Dict[str, int], List[RejectedFileRecord]]:
    """Match official ILSVRC-2012 validation images to Team T01's ten assigned classes."""
    mapping = class_mapping or load_class_mapping()
    val_root = Path(raw_val_root)
    if not val_root.is_dir():
        raise FileNotFoundError(f"Official validation image directory not found: {val_root}")

    gt_path = Path(ground_truth_path) if ground_truth_path is not None else None
    resolved_fmt = _detect_gt_format(gt_path, val_root) if gt_format == "auto" else gt_format

    excluded_set = {Path(name).name for name in (excluded_filenames or ())}
    pairs: List[Tuple[str, str]] = []

    if resolved_fmt == "wnid_folders":
        for spec in mapping.classes:
            cls_dir = val_root / spec.wordnet_id
            if not cls_dir.is_dir():
                raise FileNotFoundError(f"Missing validation class folder: {cls_dir}")
            for p in sorted(cls_dir.iterdir(), key=lambda x: x.name):
                if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS:
                    pairs.append((p.name, spec.wordnet_id))
    elif resolved_fmt == "kaggle_csv":
        assert gt_path is not None
        with gt_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                image_id = (row.get("ImageId") or row.get("image_id") or "").strip()
                pred_str = (row.get("PredictionString") or row.get("prediction_string") or "").strip()
                if not image_id or not pred_str:
                    continue
                wnid = pred_str.split()[0]
                if mapping.is_assigned_wordnet(wnid):
                    pairs.append((image_id, wnid))
    elif resolved_fmt == "wnid_csv":
        assert gt_path is not None
        with gt_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            for row in reader:
                if not row or len(row) < 2:
                    continue
                fname, wnid = row[0].strip(), row[1].strip()
                if fname.lower() in ("filename", "image", "image_id", "imageid"):
                    continue
                if mapping.is_assigned_wordnet(wnid):
                    pairs.append((fname, wnid))
    elif resolved_fmt == "wnid_txt":
        assert gt_path is not None
        with gt_path.open("r", encoding="utf-8") as fh:
            for line_idx, line in enumerate(fh, start=1):
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) >= 2:
                    fname, wnid = parts[0], parts[1]
                else:
                    fname = f"ILSVRC2012_val_{line_idx:08d}.JPEG"
                    wnid = parts[0]
                if mapping.is_assigned_wordnet(wnid):
                    pairs.append((fname, wnid))
    elif resolved_fmt == "ilsvrc_id_txt":
        assert gt_path is not None
        if synset_map_path is None:
            raise ValueError(
                "gt_format='ilsvrc_id_txt' requires synset_map_path mapping 1..1000 IDs to WordNet IDs."
            )
        id_to_wnid = _load_synset_id_to_wnid(synset_map_path)
        with gt_path.open("r", encoding="utf-8") as fh:
            for line_idx, line in enumerate(fh, start=1):
                token = line.strip()
                if not token:
                    continue
                ilsvrc_id = int(token)
                wnid = id_to_wnid.get(ilsvrc_id)
                if wnid and mapping.is_assigned_wordnet(wnid):
                    fname = f"ILSVRC2012_val_{line_idx:08d}.JPEG"
                    pairs.append((fname, wnid))
    else:
        raise ValueError(f"Unsupported val ground-truth format: {resolved_fmt!r}")

    matched: List[Tuple[Path, str, int]] = []
    excluded_records: List[RejectedFileRecord] = []
    per_class_counts: Dict[str, int] = {spec.wordnet_id: 0 for spec in mapping.classes}

    for fname, wnid in sorted(pairs, key=lambda x: (mapping.get_label(x[1]), x[0])):
        label = mapping.get_label(wnid)
        if Path(fname).name in excluded_set:
            excluded_records.append(
                RejectedFileRecord(
                    filename=Path(fname).name,
                    wordnet_id=wnid,
                    label=label,
                    source_split="official_val",
                    reason="excluded_by_config",
                )
            )
            continue

        resolved_file = _find_val_image_file(val_root, fname, wnid)
        if resolved_file is None:
            raise FileNotFoundError(
                f"Ground truth references validation image {fname!r} ({wnid}), "
                f"but no matching file was found under {val_root}."
            )
        matched.append((resolved_file, wnid, label))
        per_class_counts[wnid] += 1

    if strict_counts:
        mismatches = {
            f"{spec.label}:{spec.wordnet_id}({spec.name})": per_class_counts[spec.wordnet_id]
            for spec in mapping.classes
            if per_class_counts[spec.wordnet_id] != expected_per_class
        }
        if mismatches:
            raise ValueError(
                f"Official TEST set count mismatch (expected {expected_per_class} per class). "
                f"Investigate before continuing: {mismatches}"
            )

    return matched, per_class_counts, excluded_records


def _write_rejected_csv(path: Path, records: Sequence[RejectedFileRecord]) -> None:
    fieldnames = ["filename", "wordnet_id", "label", "source_split", "reason"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_dict())


def _write_sample_index_csv(path: Path, records: Sequence[SampleRecord]) -> None:
    fieldnames = [
        "canonical_index",
        "source_split",
        "wordnet_id",
        "label",
        "filename",
        "original_mode",
        "original_width",
        "original_height",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))


def build_subset(
    *,
    raw_train_root: PathLike,
    raw_val_root: PathLike,
    val_ground_truth_path: Optional[PathLike],
    output_dir: PathLike,
    splits_dir: PathLike,
    classes_config: Optional[PathLike] = None,
    val_ground_truth_format: str = "auto",
    synset_map_path: Optional[PathLike] = None,
    image_size: int = IMAGE_SIZE,
    max_images_per_class: int = 1300,
    expected_test_images_per_class: int = 50,
    strict_test_counts: bool = True,
    preprocessing_method: str = "aspect_preserving_center_crop",
    resampling: str = "bicubic",
    split_seed: int = 42,
    val_fraction: float = 0.10,
    train_label_efficiency_fraction: float = 0.10,
    excluded_filenames: Optional[Iterable[str]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Build the complete reproducible Team T01 canonical dataset and frozen split files."""
    mapping = load_class_mapping(classes_config)
    out_dir = ensure_dir(resolve_path(output_dir))
    spl_dir = ensure_dir(resolve_path(splits_dir))

    discovered_train, excluded_train = discover_all_train_files(
        raw_train_root,
        class_mapping=mapping,
        max_images_per_class=max_images_per_class,
        excluded_filenames=excluded_filenames,
    )

    if verbose:
        print("=== Discovered Raw Training Files per Class ===")
        for spec in mapping.classes:
            paths, _ = discovered_train[spec.wordnet_id]
            print(f"  [{spec.label}] {spec.wordnet_id} ({spec.name:<18}): {len(paths):4d} files")

    matched_test, test_counts, excluded_test = match_official_test_images(
        raw_val_root,
        val_ground_truth_path,
        class_mapping=mapping,
        gt_format=val_ground_truth_format,
        synset_map_path=synset_map_path,
        expected_per_class=expected_test_images_per_class,
        strict_counts=strict_test_counts,
        excluded_filenames=excluded_filenames,
    )

    if verbose:
        print("=== Matched Official TEST Files per Class ===")
        for spec in mapping.classes:
            print(
                f"  [{spec.label}] {spec.wordnet_id} ({spec.name:<18}): "
                f"{test_counts[spec.wordnet_id]:4d} files"
            )

    images_list: List[np.ndarray] = []
    labels_list: List[int] = []
    sample_records: List[SampleRecord] = []
    rejected_records: List[RejectedFileRecord] = [*excluded_train, *excluded_test]

    train_pool_indices: List[int] = []
    test_indices: List[int] = []

    for spec in mapping.classes:
        paths, label = discovered_train[spec.wordnet_id]
        for img_path in paths:
            try:
                arr, meta = preprocess_one_image(
                    img_path,
                    size=image_size,
                    method=preprocessing_method,
                    resampling=resampling,
                )
            except ImagePreprocessingError as exc:
                rejected_records.append(
                    RejectedFileRecord(
                        filename=img_path.name,
                        wordnet_id=spec.wordnet_id,
                        label=label,
                        source_split="train_pool",
                        reason=str(exc),
                    )
                )
                continue

            canonical_idx = len(images_list)
            images_list.append(arr)
            labels_list.append(label)
            train_pool_indices.append(canonical_idx)
            sample_records.append(
                SampleRecord(
                    canonical_index=canonical_idx,
                    source_split="train_pool",
                    wordnet_id=spec.wordnet_id,
                    label=label,
                    filename=img_path.name,
                    original_mode=meta["original_mode"],
                    original_width=meta["original_width"],
                    original_height=meta["original_height"],
                )
            )

    for img_path, wnid, label in matched_test:
        try:
            arr, meta = preprocess_one_image(
                img_path,
                size=image_size,
                method=preprocessing_method,
                resampling=resampling,
            )
        except ImagePreprocessingError as exc:
            rejected_records.append(
                RejectedFileRecord(
                    filename=img_path.name,
                    wordnet_id=wnid,
                    label=label,
                    source_split="official_val",
                    reason=str(exc),
                )
            )
            continue

        canonical_idx = len(images_list)
        images_list.append(arr)
        labels_list.append(label)
        test_indices.append(canonical_idx)
        sample_records.append(
            SampleRecord(
                canonical_index=canonical_idx,
                source_split="official_val",
                wordnet_id=wnid,
                label=label,
                filename=img_path.name,
                original_mode=meta["original_mode"],
                original_width=meta["original_width"],
                original_height=meta["original_height"],
            )
        )

    if not images_list:
        raise RuntimeError("No valid images were converted; cannot build subset.")

    images_uint8 = np.stack(images_list, axis=0).astype(np.uint8)
    labels_int64 = np.asarray(labels_list, dtype=np.int64)

    validate_storage_array(
        images_uint8,
        labels_int64,
        num_classes=mapping.num_classes,
        image_size=image_size,
        check_size_limit=True,
    )

    images_path = out_dir / "images_uint8.npy"
    labels_path = out_dir / "labels.npy"
    rejected_path = out_dir / "rejected_files.csv"
    sample_index_path = out_dir / "sample_index.csv"
    manifest_path = out_dir / "dataset_manifest.json"

    np.save(images_path, images_uint8)
    np.save(labels_path, labels_int64)
    _write_rejected_csv(rejected_path, rejected_records)
    _write_sample_index_csv(sample_index_path, sample_records)

    images_size_bytes = images_path.stat().st_size
    if images_size_bytes >= MAX_ARRAY_SIZE_BYTES:
        raise ValueError(
            f"Saved images_uint8.npy is {images_size_bytes / (1024 * 1024):.2f} MB, "
            "exceeding the 200 MB limit."
        )

    splits = create_stratified_splits(
        labels_int64,
        np.asarray(train_pool_indices, dtype=np.int64),
        np.asarray(test_indices, dtype=np.int64),
        val_fraction=val_fraction,
        train_label_efficiency_fraction=train_label_efficiency_fraction,
        seed=split_seed,
        num_classes=mapping.num_classes,
    )
    split_manifest_path = save_splits(
        splits,
        labels=labels_int64,
        splits_dir=spl_dir,
        num_classes=mapping.num_classes,
    )

    manifest: Dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "team": mapping.team,
        "dataset": mapping.dataset,
        "classes": mapping.to_metadata_list(),
        "preprocessing": {
            "image_size": image_size,
            "channels": 3,
            "color_mode": "RGB",
            "method": preprocessing_method,
            "resampling": resampling,
            "max_images_per_class": max_images_per_class,
            "selection_rule": "sorted_filename_lexicographic",
            "excluded_filenames": sorted(set(excluded_filenames or ())),
        },
        "array": {
            "filename": images_path.name,
            "shape": list(images_uint8.shape),
            "dtype": str(images_uint8.dtype),
            "file_size_bytes": int(images_size_bytes),
            "file_size_mb": round(images_size_bytes / (1024 * 1024), 3),
            "sha256": compute_sha256(images_path),
        },
        "labels": {
            "filename": labels_path.name,
            "shape": list(labels_int64.shape),
            "dtype": str(labels_int64.dtype),
            "min_label": int(labels_int64.min()),
            "max_label": int(labels_int64.max()),
            "sha256": compute_sha256(labels_path),
        },
        "counts": {
            "total_converted": int(len(images_uint8)),
            "total_rejected": int(len(rejected_records)),
            "train": int(len(splits.train)),
            "train_10pct": int(len(splits.train_10pct)),
            "val": int(len(splits.val)),
            "test": int(len(splits.test)),
        },
        "splits": {
            "seed": split_seed,
            "val_fraction": val_fraction,
            "train_label_efficiency_fraction": train_label_efficiency_fraction,
            "split_manifest": str(split_manifest_path.name),
        },
        "auxiliary_files": {
            "rejected_files_csv": rejected_path.name,
            "sample_index_csv": sample_index_path.name,
        },
    }

    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    if verbose:
        print("=== Built Canonical Team T01 Dataset ===")
        print(f"  images_uint8.npy : shape={images_uint8.shape}, dtype={images_uint8.dtype}, "
              f"size={manifest['array']['file_size_mb']:.2f} MB (< 200 MB OK)")
        print(f"  labels.npy       : shape={labels_int64.shape}, range=[{labels_int64.min()}, {labels_int64.max()}]")
        print(f"  splits           : TRAIN={len(splits.train)}, TRAIN_10%={len(splits.train_10pct)}, "
              f"VAL={len(splits.val)}, TEST={len(splits.test)}")
        print(f"  rejected files   : {len(rejected_records)} (logged to {rejected_path})")
        print(f"  SHA-256 (images) : {manifest['array']['sha256']}")

    return manifest


def build_subset_from_config(
    config_path: PathLike = "configs/shared/dataset.yaml",
    *,
    overrides: Optional[Mapping[str, Any]] = None,
    strict_test_counts: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Load dataset.yaml, apply environment and CLI overrides, and run `build_subset`."""
    cfg = load_yaml_config(config_path)
    ds_cfg = cfg["dataset"]
    prep_cfg = cfg["preprocessing"]
    split_cfg = cfg["splits"]
    paths_cfg = apply_env_path_overrides(cfg["paths"])

    if overrides:
        for key, value in overrides.items():
            if value is not None:
                paths_cfg[key] = value

    return build_subset(
        raw_train_root=paths_cfg["raw_train_root"],
        raw_val_root=paths_cfg["raw_val_root"],
        val_ground_truth_path=paths_cfg.get("val_ground_truth_path"),
        output_dir=paths_cfg["output_dir"],
        splits_dir=overrides.get("splits_dir") if overrides and overrides.get("splits_dir") else split_cfg["splits_dir"],
        classes_config=ds_cfg["classes_config"],
        val_ground_truth_format=paths_cfg.get("val_ground_truth_format", "auto"),
        synset_map_path=paths_cfg.get("synset_map_path"),
        image_size=int(ds_cfg["image_size"]),
        max_images_per_class=int(ds_cfg["max_images_per_class"]),
        expected_test_images_per_class=int(ds_cfg["expected_test_images_per_class"]),
        strict_test_counts=strict_test_counts,
        preprocessing_method=str(prep_cfg["method"]),
        resampling=str(prep_cfg["resampling"]),
        split_seed=int(split_cfg["seed"]),
        val_fraction=float(split_cfg["val_fraction"]),
        train_label_efficiency_fraction=float(split_cfg["train_label_efficiency_fraction"]),
        excluded_filenames=prep_cfg.get("excluded_filenames", []),
        verbose=verbose,
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build CSE473 Team T01 64x64 ImageNet subset and frozen splits."
    )
    parser.add_argument("--config", default="configs/shared/dataset.yaml")
    parser.add_argument("--raw-train-root", dest="raw_train_root", default=None)
    parser.add_argument("--raw-val-root", dest="raw_val_root", default=None)
    parser.add_argument("--val-ground-truth", dest="val_ground_truth_path", default=None)
    parser.add_argument("--val-ground-truth-format", dest="val_ground_truth_format", default=None)
    parser.add_argument("--synset-map", dest="synset_map_path", default=None)
    parser.add_argument("--output-dir", dest="output_dir", default=None)
    parser.add_argument("--splits-dir", dest="splits_dir", default=None)
    parser.add_argument(
        "--allow-nonstandard-test-counts",
        action="store_true",
        help="Only for tiny smoke tests; disables strict 50-per-class TEST count check.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    overrides = {
        "raw_train_root": args.raw_train_root,
        "raw_val_root": args.raw_val_root,
        "val_ground_truth_path": args.val_ground_truth_path,
        "val_ground_truth_format": args.val_ground_truth_format,
        "synset_map_path": args.synset_map_path,
        "output_dir": args.output_dir,
        "splits_dir": args.splits_dir,
    }
    build_subset_from_config(
        config_path=args.config,
        overrides=overrides,
        strict_test_counts=not args.allow_nonstandard_test_counts,
        verbose=True,
    )


if __name__ == "__main__":
    main()
