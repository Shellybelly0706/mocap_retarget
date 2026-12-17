import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from utils.recording.hand_semantics import (
    HandSemanticStore,
    default_hand_semantics_path,
)


class HandSemanticStoreTests(unittest.TestCase):
    def make_session(self, root: Path):
        directory = root / "data/1126/3align_frame/recording_1"
        directory.mkdir(parents=True)
        (directory / "frame_alignment.csv").write_text("authoritative mapping\n")
        mapping = [
            {
                "timestamp_ns": str(1_000_000_000 + frame * 10_000_000),
                "neon_source_frame": str(100 + frame),
                "mocap_source_frame": str(200 + frame * 4),
            }
            for frame in range(5)
        ]
        return SimpleNamespace(
            directory=directory,
            mapping=mapping,
            report={"clock_assumption": "test clocks are unverified"},
        )

    def test_default_path_is_a_sibling_derived_tree(self):
        session = Path("data/1126/3align_frame/recording_1")
        self.assertEqual(
            default_hand_semantics_path(session),
            Path(
                "data/1126/4annotate_semantic_label/recording_1/hand_semantics.json"
            ),
        )

    def test_default_path_supports_a_flat_aligned_session(self):
        session = Path("data/1210/3align_frame")
        self.assertEqual(
            default_hand_semantics_path(session),
            Path("data/1210/4annotate_semantic_label/hand_semantics.json"),
        )

    def test_legacy_aligned_tree_keeps_legacy_annotation_location(self):
        session = Path("data/example/aligned/recording_1")
        self.assertEqual(
            default_hand_semantics_path(session),
            Path("data/example/annotations/recording_1/hand_semantics.json"),
        )

    def test_new_interval_replaces_only_the_overlapping_hand_range(self):
        with tempfile.TemporaryDirectory() as temporary:
            session = self.make_session(Path(temporary))
            path = Path(temporary) / "annotations/hand_semantics.json"
            store = HandSemanticStore(path, session)

            store.set_interval("right", "open", 0, 4)
            store.set_interval("left", "grasp", 1, 4, confidence=0.75)
            pinch = store.set_interval("right", "pinch", 2, 3)

            self.assertEqual(
                [
                    (
                        item["semantic"],
                        item["start_aligned_frame"],
                        item["end_aligned_frame"],
                    )
                    for item in store.for_hand("right")
                ],
                [("open", 0, 1), ("pinch", 2, 3), ("open", 4, 4)],
            )
            self.assertEqual(store.at_frame("left", 3)["semantic"], "grasp")
            self.assertEqual(pinch["start_neon_source_frame"], 102)
            self.assertEqual(pinch["end_mocap_source_frame"], 212)

            document = json.loads(path.read_text())
            self.assertEqual(document["schema_version"], 1)
            self.assertEqual(document["frame_count"], 5)
            self.assertEqual(
                document["interval_convention"],
                "inclusive zero-based aligned-frame bounds",
            )
            self.assertEqual(
                document["clock_assumption"], "test clocks are unverified"
            )

            reloaded = HandSemanticStore(path, session)
            self.assertEqual(reloaded.at_frame("right", 3)["semantic"], "pinch")

    def test_clear_interval_splits_existing_annotation(self):
        with tempfile.TemporaryDirectory() as temporary:
            session = self.make_session(Path(temporary))
            path = Path(temporary) / "annotations/hand_semantics.json"
            store = HandSemanticStore(path, session)
            store.set_interval("right", "pinch", 0, 4)

            store.clear_interval("right", 2, 3)

            self.assertEqual(
                [
                    (
                        item["start_aligned_frame"],
                        item["end_aligned_frame"],
                    )
                    for item in store.for_hand("right")
                ],
                [(0, 1), (4, 4)],
            )
            self.assertIsNone(store.at_frame("right", 2))

    def test_alignment_checksum_prevents_loading_labels_on_another_timeline(self):
        with tempfile.TemporaryDirectory() as temporary:
            session = self.make_session(Path(temporary))
            path = Path(temporary) / "annotations/hand_semantics.json"
            HandSemanticStore(path, session).set_interval("right", "pinch", 2, 2)
            (session.directory / "frame_alignment.csv").write_text("changed\n")

            with self.assertRaisesRegex(ValueError, "different frame alignment"):
                HandSemanticStore(path, session)


if __name__ == "__main__":
    unittest.main()
