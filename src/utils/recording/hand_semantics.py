"""Frame-aligned manual hand-action annotations for paired recordings."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from utils.paths import REPOSITORY_ROOT


HAND_SEMANTICS = ("pinch", "open", "grasp", "release", "uncertain")
HANDS = ("left", "right")


def default_hand_semantics_path(session_directory: Path) -> Path:
    """Return a derived annotation path beside the aligned-session tree."""
    session_directory = Path(session_directory)
    if session_directory.name == "3align_frame":
        return (
            session_directory.parent
            / "4annotate_semantic_label"
            / "hand_semantics.json"
        )
    if session_directory.parent.name == "3align_frame":
        collection = session_directory.parent.parent
        return (
            collection
            / "4annotate_semantic_label"
            / session_directory.name
            / "hand_semantics.json"
        )
    if session_directory.parent.name == "aligned":
        collection = session_directory.parent.parent
        return (
            collection
            / "annotations"
            / session_directory.name
            / "hand_semantics.json"
        )
    return session_directory / "annotations" / "hand_semantics.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reported_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPOSITORY_ROOT))
    except ValueError:
        return str(path)


class HandSemanticStore:
    """Load and atomically save non-overlapping hand-semantic intervals."""

    def __init__(self, path: Path, session) -> None:
        self.path = Path(path)
        self.session = session
        self.mapping = session.mapping
        self.frame_count = len(self.mapping)
        self.alignment_path = Path(session.directory) / "frame_alignment.csv"
        self.alignment_sha256 = _sha256(self.alignment_path)
        self.annotations: list[dict[str, object]] = []
        if self.path.is_file():
            self._load()

    def _load(self) -> None:
        document = json.loads(self.path.read_text())
        if document.get("schema_version") != 1:
            raise ValueError(f"Unsupported hand-semantics schema in {self.path}")
        if document.get("frame_alignment_sha256") != self.alignment_sha256:
            raise ValueError(
                "Hand annotations were created for a different frame alignment: "
                f"{self.path}"
            )
        if document.get("frame_count") != self.frame_count:
            raise ValueError(
                "Hand annotations and the aligned recording have different frame "
                "counts"
            )
        annotations = document.get("annotations")
        if not isinstance(annotations, list):
            raise ValueError("Hand annotations must contain an annotations list")
        for annotation in annotations:
            self._validate_annotation(annotation)
        self.annotations = sorted(
            annotations,
            key=lambda item: (
                str(item["hand"]),
                int(item["start_aligned_frame"]),
            ),
        )
        self._validate_non_overlapping()

    def _validate_annotation(self, annotation: dict[str, object]) -> None:
        hand = annotation.get("hand")
        semantic = annotation.get("semantic")
        start = annotation.get("start_aligned_frame")
        end = annotation.get("end_aligned_frame")
        if hand not in HANDS or semantic not in HAND_SEMANTICS:
            raise ValueError(f"Invalid hand-semantic annotation: {annotation}")
        if not isinstance(start, int) or not isinstance(end, int):
            raise ValueError("Hand annotation frame bounds must be integers")
        if not 0 <= start <= end < self.frame_count:
            raise ValueError(f"Hand annotation is outside the recording: {annotation}")
        confidence = annotation.get("confidence")
        if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError("Hand annotation confidence must be between zero and one")

    def _validate_non_overlapping(self) -> None:
        for hand in HANDS:
            previous_end = -1
            for annotation in self.for_hand(hand):
                start = int(annotation["start_aligned_frame"])
                if start <= previous_end:
                    raise ValueError(
                        f"Overlapping {hand}-hand semantic annotations in {self.path}"
                    )
                previous_end = int(annotation["end_aligned_frame"])

    def _record(
        self,
        hand: str,
        semantic: str,
        start: int,
        end: int,
        confidence: float,
        source: str,
    ) -> dict[str, object]:
        start_row, end_row = self.mapping[start], self.mapping[end]
        return {
            "hand": hand,
            "semantic": semantic,
            "start_aligned_frame": start,
            "end_aligned_frame": end,
            "start_timestamp_ns": int(start_row["timestamp_ns"]),
            "end_timestamp_ns": int(end_row["timestamp_ns"]),
            "start_neon_source_frame": int(start_row["neon_source_frame"]),
            "end_neon_source_frame": int(end_row["neon_source_frame"]),
            "start_mocap_source_frame": int(start_row["mocap_source_frame"]),
            "end_mocap_source_frame": int(end_row["mocap_source_frame"]),
            "confidence": float(confidence),
            "source": source,
        }

    def _bounds(self, start: int, end: int) -> tuple[int, int]:
        start, end = sorted((int(start), int(end)))
        if not 0 <= start <= end < self.frame_count:
            raise ValueError("Hand annotation range is outside the recording")
        return start, end

    def _subtract(self, hand: str, start: int, end: int) -> None:
        retained: list[dict[str, object]] = []
        for annotation in self.annotations:
            old_start = int(annotation["start_aligned_frame"])
            old_end = int(annotation["end_aligned_frame"])
            if annotation["hand"] != hand or old_end < start or old_start > end:
                retained.append(annotation)
                continue
            semantic = str(annotation["semantic"])
            confidence = float(annotation["confidence"])
            source = str(annotation["source"])
            if old_start < start:
                retained.append(
                    self._record(
                        hand, semantic, old_start, start - 1, confidence, source
                    )
                )
            if old_end > end:
                retained.append(
                    self._record(hand, semantic, end + 1, old_end, confidence, source)
                )
        self.annotations = retained

    def set_interval(
        self,
        hand: str,
        semantic: str,
        start: int,
        end: int,
        confidence: float = 1.0,
        source: str = "manual_video_annotation",
    ) -> dict[str, object]:
        if hand not in HANDS:
            raise ValueError(f"Unknown hand: {hand}")
        if semantic not in HAND_SEMANTICS:
            raise ValueError(f"Unknown hand semantic: {semantic}")
        if not 0 <= confidence <= 1:
            raise ValueError("Hand annotation confidence must be between zero and one")
        start, end = self._bounds(start, end)
        self._subtract(hand, start, end)
        annotation = self._record(
            hand, semantic, start, end, confidence, source
        )
        self.annotations.append(annotation)
        self.annotations.sort(
            key=lambda item: (
                str(item["hand"]),
                int(item["start_aligned_frame"]),
            )
        )
        self.save()
        return annotation

    def clear_interval(self, hand: str, start: int, end: int) -> None:
        if hand not in HANDS:
            raise ValueError(f"Unknown hand: {hand}")
        start, end = self._bounds(start, end)
        self._subtract(hand, start, end)
        self.annotations.sort(
            key=lambda item: (
                str(item["hand"]),
                int(item["start_aligned_frame"]),
            )
        )
        self.save()

    def for_hand(self, hand: str) -> list[dict[str, object]]:
        return [item for item in self.annotations if item["hand"] == hand]

    def at_frame(self, hand: str, frame: int) -> dict[str, object] | None:
        for annotation in self.for_hand(hand):
            if (
                int(annotation["start_aligned_frame"])
                <= frame
                <= int(annotation["end_aligned_frame"])
            ):
                return annotation
        return None

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        document = {
            "schema_version": 1,
            "kind": "hand_action_semantics",
            "session_directory": _reported_path(Path(self.session.directory)),
            "frame_alignment": _reported_path(self.alignment_path),
            "frame_alignment_sha256": self.alignment_sha256,
            "frame_count": self.frame_count,
            "interval_convention": "inclusive zero-based aligned-frame bounds",
            "clock_assumption": self.session.report.get("clock_assumption"),
            "annotations": self.annotations,
        }
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(document, indent=2) + "\n")
        temporary.replace(self.path)
