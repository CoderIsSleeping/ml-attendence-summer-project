import unittest

import cv2
import numpy as np

from src.face.opencv_embedder import OpenCVFaceEmbedder
from src.face.sface_embedder import SFaceEmbedder


class SFaceResizeTest(unittest.TestCase):
    def test_downscales_large_image(self) -> None:
        img = np.zeros((2000, 1000, 3), dtype=np.uint8)
        result = SFaceEmbedder._resize_for_detection(img)
        self.assertLessEqual(max(result.shape[:2]), 1400)

    def test_upscales_small_image(self) -> None:
        img = np.zeros((200, 300, 3), dtype=np.uint8)
        result = SFaceEmbedder._resize_for_detection(img)
        self.assertEqual(min(result.shape[:2]), 320)

    def test_no_resize_needed(self) -> None:
        img = np.zeros((500, 500, 3), dtype=np.uint8)
        result = SFaceEmbedder._resize_for_detection(img)
        self.assertEqual(result.shape, (500, 500, 3))

    def test_resize_preserves_channels(self) -> None:
        img = np.zeros((3000, 2000, 3), dtype=np.uint8)
        result = SFaceEmbedder._resize_for_detection(img)
        self.assertEqual(result.ndim, 3)
        self.assertEqual(result.shape[2], 3)


class SFaceEnhanceContrastTest(unittest.TestCase):
    def test_enhances_valid_image(self) -> None:
        img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        result = SFaceEmbedder._enhance_contrast(img)
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, (100, 100, 3))

    def test_enhance_empty_image_returns_none(self) -> None:
        img = np.empty((0, 0, 3), dtype=np.uint8)
        result = SFaceEmbedder._enhance_contrast(img)
        self.assertIsNone(result)


class SFaceQualityTest(unittest.TestCase):
    def test_quality_in_range(self) -> None:
        aligned = np.ones((100, 100, 3), dtype=np.uint8) * 128
        score = SFaceEmbedder._quality(
            aligned, detector_score=1.0, image_shape=(480, 640, 3)
        )
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_quality_lower_with_blurry_image(self) -> None:
        sharp = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        blurry = cv2.GaussianBlur(sharp, (15, 15), 10)
        score_sharp = SFaceEmbedder._quality(
            sharp, detector_score=1.0, image_shape=(480, 640, 3)
        )
        score_blurry = SFaceEmbedder._quality(
            blurry, detector_score=1.0, image_shape=(480, 640, 3)
        )
        self.assertGreaterEqual(score_sharp, score_blurry)


class OpenCVEmbeddingTest(unittest.TestCase):
    def test_produces_unit_vector(self) -> None:
        face = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        vec = OpenCVFaceEmbedder._embedding(face)
        norm = float(np.linalg.norm(vec))
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_deterministic_output(self) -> None:
        face = np.ones((100, 100), dtype=np.uint8) * 128
        vec1 = OpenCVFaceEmbedder._embedding(face)
        vec2 = OpenCVFaceEmbedder._embedding(face)
        np.testing.assert_array_equal(vec1, vec2)

    def test_different_inputs_different_embeddings(self) -> None:
        dark = np.zeros((100, 100), dtype=np.uint8)
        bright = np.ones((100, 100), dtype=np.uint8) * 255
        v1 = OpenCVFaceEmbedder._embedding(dark)
        v2 = OpenCVFaceEmbedder._embedding(bright)
        norm_diff = float(np.linalg.norm(v1 - v2))
        self.assertGreater(norm_diff, 0.001)


class OpenCVQualityTest(unittest.TestCase):
    def test_quality_in_range(self) -> None:
        face = np.ones((100, 100), dtype=np.uint8) * 128
        score = OpenCVFaceEmbedder._quality(face, image_shape=(480, 640, 3))
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_quality_higher_for_brightness_midpoint(self) -> None:
        mid = np.ones((100, 100), dtype=np.uint8) * 128
        dark = np.zeros((100, 100), dtype=np.uint8)
        score_mid = OpenCVFaceEmbedder._quality(mid, image_shape=(480, 640, 3))
        score_dark = OpenCVFaceEmbedder._quality(
            dark, image_shape=(480, 640, 3)
        )
        self.assertGreater(score_mid, score_dark)


class FaceResultDataclassTest(unittest.TestCase):
    def test_face_result_construction(self) -> None:
        from src.face.sface_embedder import FaceResult as SFaceResult

        result = SFaceResult(
            embedding=np.array([1.0, 2.0, 3.0]),
            bbox=(10, 20, 100, 200),
            quality_score=0.85,
        )
        self.assertEqual(result.bbox, (10, 20, 100, 200))
        self.assertEqual(result.quality_score, 0.85)
        self.assertEqual(len(result.embedding), 3)

    def test_face_result_is_frozen(self) -> None:
        from src.face.sface_embedder import FaceResult as SFaceResult

        result = SFaceResult(
            embedding=np.array([1.0]),
            bbox=(0, 0, 10, 10),
            quality_score=0.5,
        )
        with self.assertRaises(AttributeError):
            result.quality_score = 0.9
