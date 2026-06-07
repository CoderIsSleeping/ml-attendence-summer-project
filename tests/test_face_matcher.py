import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.database.db import (
    StudentMatch,
    add_face_embedding,
    connect,
    init_db,
    upsert_student,
)
from src.face.matcher import cosine_similarity, find_best_match


class CosineSimilarityTest(unittest.TestCase):
    def test_identical_vectors(self) -> None:
        a = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        result = cosine_similarity(a, a)
        self.assertAlmostEqual(result, 1.0, places=6)

    def test_orthogonal_vectors(self) -> None:
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        result = cosine_similarity(a, b)
        self.assertAlmostEqual(result, 0.0, places=6)

    def test_opposite_vectors(self) -> None:
        a = np.array([1.0], dtype=np.float32)
        b = np.array([-1.0], dtype=np.float32)
        result = cosine_similarity(a, b)
        self.assertAlmostEqual(result, -1.0, places=6)

    def test_zero_vector_does_not_crash(self) -> None:
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.zeros(3, dtype=np.float32)
        result = cosine_similarity(a, b)
        self.assertTrue(np.isfinite(result))


class FindBestMatchTest(unittest.TestCase):
    def _setup(self, tmp_dir: str) -> tuple:
        db_path = Path(tmp_dir) / "test.sqlite3"
        init_db(db_path)
        conn = connect(db_path)
        return conn

    def test_exact_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            conn = self._setup(tmp_dir)
            try:
                vector = np.ones(128, dtype=np.float32)
                vector = vector / np.linalg.norm(vector)
                sid = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                add_face_embedding(
                    conn,
                    student_id=sid,
                    vector=vector,
                    image_path=None,
                    quality_score=0.9,
                )
                match = find_best_match(conn, vector, threshold=0.5)
                self.assertIsNotNone(match)
                self.assertEqual(match.roll_no, "101")
                self.assertEqual(match.student_id, sid)
                self.assertGreaterEqual(match.score, 0.5)
            finally:
                conn.close()

    def test_below_threshold_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            conn = self._setup(tmp_dir)
            try:
                stored = np.ones(128, dtype=np.float32)
                stored = stored / np.linalg.norm(stored)
                sid = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                add_face_embedding(
                    conn,
                    student_id=sid,
                    vector=stored,
                    image_path=None,
                    quality_score=0.9,
                )
                query = np.zeros(128, dtype=np.float32)
                query[0] = 1.0
                match = find_best_match(conn, query, threshold=0.99)
                self.assertIsNone(match)
            finally:
                conn.close()

    def test_ambiguous_match_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            conn = self._setup(tmp_dir)
            try:
                vector = np.ones(128, dtype=np.float32)
                vector = vector / np.linalg.norm(vector)
                for roll in ["101", "102"]:
                    sid = upsert_student(
                        conn,
                        roll_no=roll,
                        name=f"Student {roll}",
                        branch="CSE",
                        batch="2026",
                    )
                    add_face_embedding(
                        conn,
                        student_id=sid,
                        vector=vector,
                        image_path=None,
                        quality_score=0.9,
                    )
                match = find_best_match(
                    conn, vector, threshold=0.5, min_margin=0.03
                )
                self.assertIsNone(match)
            finally:
                conn.close()

    def test_match_includes_score_and_margin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            conn = self._setup(tmp_dir)
            try:
                stored = np.array([1.0, 0.0], dtype=np.float32)
                sid1 = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                add_face_embedding(
                    conn,
                    student_id=sid1,
                    vector=stored,
                    image_path=None,
                    quality_score=0.9,
                )
                stored2 = np.array([0.0, 1.0], dtype=np.float32)
                sid2 = upsert_student(
                    conn, roll_no="102", name="Bob", branch="ECE", batch="2026"
                )
                add_face_embedding(
                    conn,
                    student_id=sid2,
                    vector=stored2,
                    image_path=None,
                    quality_score=0.9,
                )
                query = np.array([1.0, 0.0], dtype=np.float32)
                match = find_best_match(conn, query, threshold=0.5, min_margin=0.03)
                self.assertIsNotNone(match)
                self.assertAlmostEqual(match.score, 1.0, places=5)
                self.assertIsNotNone(match.second_score)
                self.assertAlmostEqual(match.second_score, 0.0, places=5)
                self.assertIsNotNone(match.margin)
                self.assertGreater(match.margin, 0.03)
            finally:
                conn.close()

    def test_empty_db_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            conn = self._setup(tmp_dir)
            try:
                vector = np.ones(128, dtype=np.float32)
                match = find_best_match(conn, vector, threshold=0.5)
                self.assertIsNone(match)
            finally:
                conn.close()

    def test_shape_mismatch_skipped_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            conn = self._setup(tmp_dir)
            try:
                stored = np.ones(128, dtype=np.float32)
                sid = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                add_face_embedding(
                    conn,
                    student_id=sid,
                    vector=stored,
                    image_path=None,
                    quality_score=0.9,
                )
                query = np.ones(64, dtype=np.float32)
                match = find_best_match(conn, query, threshold=0.5)
                self.assertIsNone(match)
            finally:
                conn.close()

    def test_multiple_students_correct_winner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            conn = self._setup(tmp_dir)
            try:
                v_alice = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                v_bob = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                v_charlie = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                sid_a = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                add_face_embedding(
                    conn,
                    student_id=sid_a,
                    vector=v_alice,
                    image_path=None,
                    quality_score=0.9,
                )
                sid_b = upsert_student(
                    conn, roll_no="102", name="Bob", branch="ECE", batch="2026"
                )
                add_face_embedding(
                    conn,
                    student_id=sid_b,
                    vector=v_bob,
                    image_path=None,
                    quality_score=0.9,
                )
                sid_c = upsert_student(
                    conn,
                    roll_no="103",
                    name="Charlie",
                    branch="ME",
                    batch="2026",
                )
                add_face_embedding(
                    conn,
                    student_id=sid_c,
                    vector=v_charlie,
                    image_path=None,
                    quality_score=0.9,
                )
                match = find_best_match(
                    conn, v_alice, threshold=0.5, min_margin=0.03
                )
                self.assertIsNotNone(match)
                self.assertEqual(match.roll_no, "101")
                self.assertEqual(match.name, "Alice")
            finally:
                conn.close()
