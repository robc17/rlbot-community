"""Run: python3 -m unittest test_pile (no dependencies)."""
import threading
import time
import unittest

from pile import Pile


class PileTest(unittest.TestCase):
    def setUp(self):
        self.pile = Pile(low=100, backup_stop=150, capacity=200)

    def test_backup_plays_only_while_low(self):
        self.assertTrue(self.pile.backup_play)
        self.pile.add(120)
        self.assertTrue(self.pile.backup_play)  # keeps going until backup_stop
        self.pile.add(40)
        self.assertFalse(self.pile.backup_play)
        self.pile.remove(50)
        self.assertFalse(self.pile.backup_play)  # 110: not low yet
        self.pile.remove(20)
        self.assertTrue(self.pile.backup_play)

    def test_full_then_room(self):
        self.pile.add(200)
        self.assertTrue(self.pile.full)
        self.assertEqual(self.pile.add(10), "full")
        threading.Timer(0.1, self.pile.remove, [100]).start()
        start = time.monotonic()
        self.assertEqual(self.pile.add(10, max_wait=5), "added")
        self.assertLess(time.monotonic() - start, 2)
        self.assertEqual(self.pile.waiting, 110)

    def test_retry_counted_once(self):
        self.assertEqual(self.pile.add(10, "a"), "added")
        self.assertEqual(self.pile.add(10, "a"), "duplicate")
        self.assertEqual(self.pile.waiting, 10)

    def test_refused_batch_can_be_retried(self):
        self.pile.add(200)
        self.assertEqual(self.pile.add(10, "a"), "full")
        self.pile.remove(200)
        self.assertEqual(self.pile.add(10, "a"), "added")


if __name__ == "__main__":
    unittest.main()
