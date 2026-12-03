import unittest

from src.face.engine import create_face_embedder


class EngineFactoryTest(unittest.TestCase):
    def test_create_returns_embedder(self) -> None:
        embedder = create_face_embedder()
        self.assertIsNotNone(embedder)

    def test_embedder_has_detect_largest_method(self) -> None:
        embedder = create_face_embedder()
        self.assertTrue(hasattr(embedder, "detect_largest"))
        self.assertTrue(callable(embedder.detect_largest))
