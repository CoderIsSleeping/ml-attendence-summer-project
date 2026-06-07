import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.database.db import (
    add_face_embedding,
    connect,
    init_db,
    upsert_student,
)
from src.face.index import FaceIndex


class FaceIndexTest(unittest.TestCase):
    def _setup(self, tmp_dir: str) -> tuple:
        db_path = Path(tmp_dir) / "test.sqlite3"
        init_db(db_path)
        conn = connect(db_path)
        return conn

    def test_load_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            conn = self._setup(tmp_dir)
            try:
                index = FaceIndex.load(conn)
                self.assertEqual(len(index.students), 0)
                self.assertEqual(index.matrix.size, 0)
            finally:
                conn.close()

    def test_find_best_empty_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            conn = self._setup(tmp_dir)
            try:
                index = FaceIndex.load(conn)
                result = index.find_best(
                    np.array([1.0, 0.0], dtype=np.float32), threshold=0.5
                )
                self.assertIsNone(result)
            finally:
                conn.close()

    def test_find_best_exact_match(self) -> None:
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
                index = FaceIndex.load(conn)
                match = index.find_best(vector, threshold=0.5)
                self.assertIsNotNone(match)
                self.assertEqual(match.roll_no, "101")
                self.assertEqual(match.student_id, sid)
            finally:
                conn.close()

    def test_find_best_below_threshold_returns_none(self) -> None:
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
                index = FaceIndex.load(conn)
                query = np.zeros(128, dtype=np.float32)
                query[0] = 1.0
                match = index.find_best(query, threshold=0.99)
                self.assertIsNone(match)
            finally:
                conn.close()

    def test_find_best_ambiguous_returns_none(self) -> None:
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
                index = FaceIndex.load(conn)
                match = index.find_best(vector, threshold=0.5, min_margin=0.03)
                self.assertIsNone(match)
            finally:
                conn.close()

    def test_find_best_shape_mismatch_returns_none(self) -> None:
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
                index = FaceIndex.load(conn)
                query = np.ones(64, dtype=np.float32)
                match = index.find_best(query, threshold=0.5)
                self.assertIsNone(match)
            finally:
                conn.close()

    def test_find_best_single_student_no_second_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            conn = self._setup(tmp_dir)
            try:
                vector = np.array([1.0, 0.0], dtype=np.float32)
                sid = upsert_student(
                    conn, roll_no="101", name="Solo", branch="CSE", batch="2026"
                )
                add_face_embedding(
                    conn,
                    student_id=sid,
                    vector=vector,
                    image_path=None,
                    quality_score=0.9,
                )
                index = FaceIndex.load(conn)
                match = index.find_best(vector, threshold=0.5, min_margin=0.03)
                self.assertIsNotNone(match)
                self.assertIsNone(match.second_score)
                self.assertIsNone(match.margin)
            finally:
                conn.close()

    def test_load_normalizes_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            conn = self._setup(tmp_dir)
            try:
                vector = np.array([2.0, 0.0], dtype=np.float32)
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
                index = FaceIndex.load(conn)
                self.assertGreater(index.matrix.size, 0)
                row_norm = float(np.linalg.norm(index.matrix[0]))
                self.assertAlmostEqual(row_norm, 1.0, places=5)
            finally:
                conn.close()
