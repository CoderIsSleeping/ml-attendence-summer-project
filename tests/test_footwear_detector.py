import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.footwear.detector import Detection, FootwearDetector, draw_detections


class FootwearDetectorInitTest(unittest.TestCase):
    def test_missing_model_path_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            FootwearDetector("nonexistent_model_file.pt")

    def test_directory_path_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(FileNotFoundError):
                FootwearDetector(tmp_dir)


class DrawDetectionsTest(unittest.TestCase):
    def test_empty_detections_returns_copy(self) -> None:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = draw_detections(frame, [])
        self.assertEqual(result.shape, frame.shape)
        self.assertIsNot(result, frame)
        np.testing.assert_array_equal(result, frame)

    def test_with_detections_draws_boxes(self) -> None:
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        detections = [
            Detection(label="shoe", confidence=0.85, bbox=(10, 20, 50, 60))
        ]
        result = draw_detections(frame, detections)
        self.assertEqual(result.shape, frame.shape)
        self.assertIsNot(result, frame)
        self.assertGreater(np.sum(result), 0)


class DetectionDataclassTest(unittest.TestCase):
    def test_construction(self) -> None:
        det = Detection(label="shoe", confidence=0.85, bbox=(10, 20, 50, 60))
        self.assertEqual(det.label, "shoe")
        self.assertEqual(det.confidence, 0.85)
        self.assertEqual(det.bbox, (10, 20, 50, 60))

    def test_frozen(self) -> None:
        det = Detection(label="shoe", confidence=0.5, bbox=(0, 0, 1, 1))
        with self.assertRaises(AttributeError):
            det.label = "sneaker"
