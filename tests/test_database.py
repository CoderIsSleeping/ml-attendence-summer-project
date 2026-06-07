import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from src.database.db import (
    StudentMatch,
    add_face_embedding,
    connect,
    get_or_create_session,
    init_db,
    iter_embeddings,
    mark_attendance,
    recently_marked,
    upsert_student,
)


class DatabaseTest(unittest.TestCase):
    def test_init_db_creates_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                cursor = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                )
                tables = [row["name"] for row in cursor.fetchall()]
                self.assertIn("students", tables)
                self.assertIn("face_embeddings", tables)
                self.assertIn("attendance_sessions", tables)
                self.assertIn("attendance_records", tables)
            finally:
                conn.close()

    def test_connect_creates_parent_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "subdir" / "deeper" / "test.sqlite3"
            conn = connect(db_path)
            try:
                self.assertTrue(db_path.parent.exists())
            finally:
                conn.close()

    def test_upsert_student_creates_and_returns_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                student_id = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                self.assertIsInstance(student_id, int)
                self.assertGreater(student_id, 0)
            finally:
                conn.close()

    def test_upsert_student_updates_on_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                first_id = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                second_id = upsert_student(
                    conn, roll_no="101", name="Alice Updated", branch="ECE", batch="2026"
                )
                self.assertEqual(first_id, second_id)
                row = conn.execute(
                    "SELECT name, branch FROM students WHERE student_id = ?", (first_id,)
                ).fetchone()
                self.assertEqual(row["name"], "Alice Updated")
                self.assertEqual(row["branch"], "ECE")
            finally:
                conn.close()

    def test_add_face_embedding_stores_correctly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                student_id = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                original = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
                add_face_embedding(
                    conn,
                    student_id=student_id,
                    vector=original,
                    image_path="photos/alice.jpg",
                    quality_score=0.95,
                )
                row = conn.execute(
                    "SELECT vector_json, image_path, quality_score FROM face_embeddings WHERE student_id = ?",
                    (student_id,),
                ).fetchone()
                import json

                restored = np.array(json.loads(row["vector_json"]), dtype=np.float32)
                np.testing.assert_array_almost_equal(original, restored)
                self.assertEqual(row["image_path"], "photos/alice.jpg")
                self.assertAlmostEqual(row["quality_score"], 0.95)
            finally:
                conn.close()

    def test_iter_embeddings_returns_all_active(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                s1 = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                s2 = upsert_student(
                    conn, roll_no="102", name="Bob", branch="ECE", batch="2026"
                )
                add_face_embedding(
                    conn,
                    student_id=s1,
                    vector=np.array([1.0, 0.0], dtype=np.float32),
                    image_path=None,
                    quality_score=0.9,
                )
                add_face_embedding(
                    conn,
                    student_id=s2,
                    vector=np.array([0.0, 1.0], dtype=np.float32),
                    image_path=None,
                    quality_score=0.8,
                )
                results = list(iter_embeddings(conn))
                self.assertEqual(len(results), 2)
                roll_nos = {row["roll_no"] for row, _ in results}
                self.assertIn("101", roll_nos)
                self.assertIn("102", roll_nos)
            finally:
                conn.close()

    def test_iter_embeddings_skips_inactive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                student_id = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                add_face_embedding(
                    conn,
                    student_id=student_id,
                    vector=np.array([1.0, 0.0], dtype=np.float32),
                    image_path=None,
                    quality_score=0.9,
                )
                conn.execute(
                    "UPDATE students SET status = 'inactive' WHERE student_id = ?",
                    (student_id,),
                )
                results = list(iter_embeddings(conn))
                self.assertEqual(len(results), 0)
            finally:
                conn.close()

    def test_iter_embeddings_empty_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                results = list(iter_embeddings(conn))
                self.assertEqual(len(results), 0)
            finally:
                conn.close()

    def test_get_or_create_session_creates_new(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                session_id = get_or_create_session(conn, "morning")
                self.assertIsInstance(session_id, int)
                self.assertGreater(session_id, 0)
            finally:
                conn.close()

    def test_get_or_create_session_returns_existing_same_day(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                first = get_or_create_session(conn, "morning")
                second = get_or_create_session(conn, "morning")
                self.assertEqual(first, second)
            finally:
                conn.close()

    def test_get_or_create_session_different_name_on_same_day(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                s1 = get_or_create_session(conn, "morning")
                s2 = get_or_create_session(conn, "evening")
                self.assertNotEqual(s1, s2)
            finally:
                conn.close()

    def test_mark_attendance_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                student_id = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                session_id = get_or_create_session(conn, "default")
                result = mark_attendance(
                    conn,
                    student_id=student_id,
                    session_id=session_id,
                    face_score=0.95,
                    presence_score=0.85,
                )
                self.assertTrue(result)
            finally:
                conn.close()

    def test_mark_attendance_duplicate_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                student_id = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                session_id = get_or_create_session(conn, "default")
                self.assertTrue(
                    mark_attendance(
                        conn,
                        student_id=student_id,
                        session_id=session_id,
                        face_score=0.95,
                        presence_score=0.85,
                    )
                )
                self.assertFalse(
                    mark_attendance(
                        conn,
                        student_id=student_id,
                        session_id=session_id,
                        face_score=0.95,
                        presence_score=0.85,
                    )
                )
            finally:
                conn.close()

    def test_mark_attendance_different_session_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                student_id = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                s1 = get_or_create_session(conn, "morning")
                s2 = get_or_create_session(conn, "evening")
                self.assertTrue(
                    mark_attendance(
                        conn,
                        student_id=student_id,
                        session_id=s1,
                        face_score=1.0,
                        presence_score=1.0,
                    )
                )
                self.assertTrue(
                    mark_attendance(
                        conn,
                        student_id=student_id,
                        session_id=s2,
                        face_score=1.0,
                        presence_score=1.0,
                    )
                )
            finally:
                conn.close()

    def test_recently_marked_within_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                student_id = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                session_id = get_or_create_session(conn, "default")
                mark_attendance(
                    conn,
                    student_id=student_id,
                    session_id=session_id,
                    face_score=1.0,
                    presence_score=1.0,
                )
                result = recently_marked(
                    conn, student_id=student_id, cooldown_minutes=30
                )
                self.assertTrue(result)
            finally:
                conn.close()

    def test_recently_marked_outside_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                student_id = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                session_id = get_or_create_session(conn, "default")
                old_time = (
                    datetime.now() - timedelta(hours=2)
                ).isoformat(timespec="seconds")
                conn.execute(
                    "INSERT INTO attendance_records "
                    "(student_id, session_id, timestamp, face_score, presence_score, decision_status) "
                    "VALUES (?, ?, ?, 1.0, 1.0, 'present')",
                    (student_id, session_id, old_time),
                )
                result = recently_marked(
                    conn, student_id=student_id, cooldown_minutes=30
                )
                self.assertFalse(result)
            finally:
                conn.close()

    def test_recently_marked_never_marked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.sqlite3"
            init_db(db_path)
            conn = connect(db_path)
            try:
                student_id = upsert_student(
                    conn, roll_no="101", name="Alice", branch="CSE", batch="2026"
                )
                result = recently_marked(
                    conn, student_id=student_id, cooldown_minutes=30
                )
                self.assertFalse(result)
            finally:
                conn.close()

    def test_student_match_dataclass(self) -> None:
        match = StudentMatch(
            student_id=1,
            roll_no="101",
            name="Alice",
            branch="CSE",
            batch="2026",
            score=0.95,
        )
        self.assertEqual(match.student_id, 1)
        self.assertEqual(match.roll_no, "101")
        self.assertEqual(match.name, "Alice")
        self.assertEqual(match.branch, "CSE")
        self.assertEqual(match.batch, "2026")
        self.assertEqual(match.score, 0.95)
        self.assertIsNone(match.second_score)
        self.assertIsNone(match.margin)

    def test_student_match_is_frozen(self) -> None:
        match = StudentMatch(
            student_id=1,
            roll_no="101",
            name="Alice",
            branch="CSE",
            batch="2026",
            score=0.9,
        )
        with self.assertRaises(AttributeError):
            match.score = 0.99
