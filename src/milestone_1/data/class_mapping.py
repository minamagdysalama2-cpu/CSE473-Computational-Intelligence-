"""Team T01 fixed ImageNet class mapping loaded from configs/shared/classes.json."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.common.data_contracts.contracts import NUM_CLASSES, ClassSpec
from src.common.utilities.config import load_json_config
from src.common.utilities.paths import PathLike, resolve_path

DEFAULT_CLASSES_CONFIG = Path("configs/shared/classes.json")


@dataclass(frozen=True)
class ClassMapping:
    """Immutable 1-to-1 mapping between labels (0..9), WordNet IDs, and class names."""

    team: str
    dataset: str
    classes: Tuple[ClassSpec, ...]
    wordnet_to_label: Dict[str, int]
    label_to_wordnet: Dict[int, str]
    label_to_name: Dict[int, str]
    name_to_label: Dict[str, int]

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def wordnet_ids(self) -> Tuple[str, ...]:
        return tuple(c.wordnet_id for c in self.classes)

    @property
    def class_names(self) -> Tuple[str, ...]:
        return tuple(c.name for c in self.classes)

    def get_label(self, wordnet_id: str) -> int:
        if wordnet_id not in self.wordnet_to_label:
            raise KeyError(
                f"WordNet ID {wordnet_id!r} is not one of Team {self.team}'s assigned classes."
            )
        return self.wordnet_to_label[wordnet_id]

    def get_wordnet_id(self, label: int) -> str:
        if label not in self.label_to_wordnet:
            raise KeyError(
                f"Label {label!r} out of range; expected integer in 0..{self.num_classes - 1}."
            )
        return self.label_to_wordnet[label]

    def get_name(self, label: int) -> str:
        if label not in self.label_to_name:
            raise KeyError(
                f"Label {label!r} out of range; expected integer in 0..{self.num_classes - 1}."
            )
        return self.label_to_name[label]

    def is_assigned_wordnet(self, wordnet_id: str) -> bool:
        return wordnet_id in self.wordnet_to_label

    def to_metadata_list(self) -> List[dict]:
        return [
            {"label": c.label, "wordnet_id": c.wordnet_id, "name": c.name}
            for c in self.classes
        ]


def load_class_mapping(
    config_path: Optional[PathLike] = None,
    *,
    expected_num_classes: int = NUM_CLASSES,
) -> ClassMapping:
    """Load and validate Team T01's shared class mapping JSON."""
    path = resolve_path(config_path or DEFAULT_CLASSES_CONFIG)
    raw = load_json_config(path)

    entries = raw.get("classes")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Invalid classes config at {path}: missing non-empty 'classes' list.")

    specs: List[ClassSpec] = []
    seen_labels: set[int] = set()
    seen_wnids: set[str] = set()
    seen_names: set[str] = set()

    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(f"Class entry {idx} in {path} must be an object.")
        for required_key in ("label", "wordnet_id", "name"):
            if required_key not in item:
                raise ValueError(f"Class entry {idx} in {path} missing key {required_key!r}.")

        label = item["label"]
        wnid = str(item["wordnet_id"]).strip()
        name = str(item["name"]).strip()

        if not isinstance(label, int) or isinstance(label, bool):
            raise ValueError(f"Class entry {idx} label must be an int, got {label!r}.")
        if not wnid or not name:
            raise ValueError(f"Class entry {idx} has empty wordnet_id or name.")
        if label in seen_labels:
            raise ValueError(f"Duplicate label {label} in {path}.")
        if wnid in seen_wnids:
            raise ValueError(f"Duplicate wordnet_id {wnid!r} in {path}.")
        if name in seen_names:
            raise ValueError(f"Duplicate class name {name!r} in {path}.")

        seen_labels.add(label)
        seen_wnids.add(wnid)
        seen_names.add(name)
        specs.append(ClassSpec(label=label, wordnet_id=wnid, name=name))

    specs.sort(key=lambda c: c.label)

    if len(specs) != expected_num_classes:
        raise ValueError(
            f"Expected {expected_num_classes} classes in {path}, found {len(specs)}."
        )
    expected_labels: Sequence[int] = list(range(expected_num_classes))
    actual_labels = [c.label for c in specs]
    if actual_labels != list(expected_labels):
        raise ValueError(
            f"Class labels in {path} must be contiguous 0..{expected_num_classes - 1}, got {actual_labels}."
        )

    return ClassMapping(
        team=str(raw.get("team", "T01")),
        dataset=str(raw.get("dataset", "ILSVRC-2012")),
        classes=tuple(specs),
        wordnet_to_label={c.wordnet_id: c.label for c in specs},
        label_to_wordnet={c.label: c.wordnet_id for c in specs},
        label_to_name={c.label: c.name for c in specs},
        name_to_label={c.name: c.label for c in specs},
    )
