import unittest

from src.fusion.decision import IdentityVoteWindow, StableIdentity


class IdentityVoteWindowTest(unittest.TestCase):
    def test_initial_empty_returns_none(self) -> None:
        window = IdentityVoteWindow(window_size=4, required_votes=3)
        result = window.add(None)
        self.assertIsNone(result)

    def test_below_required_returns_none(self) -> None:
        window = IdentityVoteWindow(window_size=5, required_votes=3)
        self.assertIsNone(window.add(1))
        self.assertIsNone(window.add(1))

    def test_at_required_returns_stable_identity(self) -> None:
        window = IdentityVoteWindow(window_size=5, required_votes=3)
        window.add(1)
        window.add(1)
        result = window.add(1)
        self.assertIsNotNone(result)
        self.assertIsInstance(result, StableIdentity)
        self.assertEqual(result.student_id, 1)
        self.assertEqual(result.count, 3)

    def test_none_input_does_not_occupy_slot(self) -> None:
        window = IdentityVoteWindow(window_size=3, required_votes=2)
        window.add(None)
        window.add(None)
        result = window.add(1)
        self.assertIsNone(result)

    def test_all_none_returns_none(self) -> None:
        window = IdentityVoteWindow(window_size=4, required_votes=2)
        for _ in range(4):
            window.add(None)
        result = window.add(None)
        self.assertIsNone(result)

    def test_sliding_window_drops_oldest(self) -> None:
        window = IdentityVoteWindow(window_size=3, required_votes=2)
        window.add(1)
        window.add(1)
        window.add(1)
        self.assertIsNotNone(window.add(1))
        window.add(2)
        window.add(2)
        result = window.add(2)
        self.assertIsNotNone(result)
        self.assertEqual(result.student_id, 2)

    def test_most_common_identity_wins(self) -> None:
        window = IdentityVoteWindow(window_size=5, required_votes=3)
        for sid in [1, 1, 2, 1]:
            window.add(sid)
        result = window.add(2)
        self.assertIsNotNone(result)
        self.assertEqual(result.student_id, 1)
        self.assertEqual(result.count, 3)

    def test_different_configurations(self) -> None:
        w1 = IdentityVoteWindow(window_size=1, required_votes=1)
        self.assertIsNotNone(w1.add(42))

        w2 = IdentityVoteWindow(window_size=10, required_votes=10)
        for _ in range(9):
            self.assertIsNone(w2.add(7))
        self.assertIsNotNone(w2.add(7))

        w3 = IdentityVoteWindow(window_size=5, required_votes=1)
        self.assertIsNotNone(w3.add(99))
