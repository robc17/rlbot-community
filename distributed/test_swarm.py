"""Run: python3 -m unittest test_swarm"""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import settings
from points import Points
from screening import Result, Screener

DAY = 86400.0
T0 = 20_000 * DAY


def contribute(points, user, start, hours, rate, machines=1):
    """One result a minute from each machine."""
    for minute in range(int(hours * 60)):
        for _ in range(machines):
            points.credit(user, 60, int(rate * 60), start + (minute + 1) * 60)


class PointsTest(unittest.TestCase):
    def setUp(self):
        self.p = Points(os.path.join(tempfile.mkdtemp(), "p.json"))

    def test_dedication_beats_power(self):
        contribute(self.p, "cluster", T0, 5, 160_000)  # ~200 cores, one afternoon
        for day in range(3):
            contribute(self.p, "regular", T0 + day * DAY, 3, 6_000)  # 8 cores, 3h a day
        board = self.p.leaderboard(now=T0 + 3 * DAY)
        self.assertEqual(board[0]["user"], "regular")
        self.assertAlmostEqual(board[1]["points"], 75, delta=1)

    def test_more_machines_do_not_add_hours(self):
        contribute(self.p, "one", T0, 2, 6_000)
        contribute(self.p, "many", T0, 2, 6_000, machines=20)
        self.assertAlmostEqual(self.p.of("one")["points"], self.p.of("many")["points"], delta=0.1)

    def test_streak_grows_and_resets(self):
        for day in range(3):
            contribute(self.p, "a", T0 + day * DAY, 1.1, 1000)
        self.assertEqual(self.p.of("a")["streak"], 3)
        contribute(self.p, "a", T0 + 5 * DAY, 1.1, 1000)
        self.assertEqual(self.p.of("a")["streak"], 1)

    def test_anonymous_not_ranked_and_saved_to_disk(self):
        contribute(self.p, "anonymous", T0, 1, 1000)
        contribute(self.p, "a", T0, 1, 1000)
        self.p.save()
        again = Points(self.p.path)
        self.assertEqual([r["user"] for r in again.leaderboard(now=T0)], ["a"])
        self.assertGreater(again.of("anonymous")["points"], 10)


class SettingsTest(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.dict(os.environ, {"CSBOT_HOME": tempfile.mkdtemp()})
        patch.start()
        self.addCleanup(patch.stop)

    def test_three_ways_to_run(self):
        with self.assertRaises(settings.NoUser):
            settings.resolve_user(None, False)
        self.assertEqual(settings.resolve_user("Bud", False), ("Bud", "given"))
        self.assertEqual(settings.resolve_user(None, False), ("Bud", "saved"))
        self.assertEqual(settings.resolve_user(None, True)[0], "anonymous")
        self.assertEqual(settings.resolve_user(None, False), ("Bud", "saved"))  # -anon didn't forget it
        self.assertEqual(settings.resolve_user("Other", False)[0], "Other")
        self.assertEqual(settings.resolve_user(None, False)[0], "Other")

    def test_machine_id_is_stable(self):
        self.assertEqual(settings.machine_id(), settings.machine_id())

    def test_names(self):
        for bad in ("", "|x|", "<b>", "a" * 25, "[x](http://y)", " a", "a "):
            self.assertFalse(settings.valid_name(bad), bad)
        for good in ("qu.ack_", "wsl2-benchmark", "Bud 2"):
            self.assertTrue(settings.valid_name(good), good)


class ScreeningTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.true = rng.normal(size=2000).astype(np.float32)
        self.honest = lambda user, **k: Result(user, user, self.true + rng.normal(size=2000).astype(np.float32), 100_000, accepted_before=99, **k)

    def test_flags_the_huge_one_only(self):
        huge = self.honest("huge"); huge.delta = huge.delta * 50
        results = [self.honest(f"u{i}") for i in range(5)] + [huge]
        s = Screener(1500)
        s.screen(results)
        self.assertEqual([r.user for r in results if r.flags], ["huge"])
        merged = s.merge(results)
        self.assertGreater(merged @ self.true / np.linalg.norm(merged) / np.linalg.norm(self.true), 0.85)

    def test_unrelated_honest_results_are_not_flagged(self):
        rng = np.random.default_rng(1)
        s = Screener(1500)
        for _ in range(30):
            results = [Result(u, u, rng.normal(size=2000).astype(np.float32), 1000) for u in "abc"]
            s.screen(results)
            self.assertFalse(any(r.flags for r in results))
        self.assertLess(max(r.drift for r in results), 3)

    def test_steady_push_shows_as_drift(self):
        s = Screener(1500)
        for _ in range(30):
            r = self.honest("pusher"); s.screen([r])
        self.assertGreater(r.drift, 5)

    def test_behaviour_is_checked_and_limited(self):
        s = Screener(1500, behaviour_change=lambda d: 0.01 * float(np.mean(d**2)))
        bad = self.honest("bad"); bad.delta = bad.delta * 3  # under the size limit
        results = [self.honest(f"u{i}") for i in range(4)] + [bad]
        s.screen(results)
        self.assertEqual([r.user for r in results if r.flags], ["bad"])
        actor_only = lambda d: float(np.mean(d[:1500] ** 2))
        s = Screener(1500, behaviour_change=actor_only)
        self.assertLessEqual(actor_only(s.merge(results)), 0.031)

    def test_one_person_cannot_dominate(self):
        results = [self.honest("a"), self.honest("b"), self.honest("c")] + [self.honest("farm") for _ in range(30)]
        s = Screener(1500); s.screen(results); s.merge(results)
        share = sum(r.weight for r in results if r.user == "farm") / sum(r.weight for r in results)
        self.assertLess(share, 0.42)


class LateResultTest(unittest.TestCase):
    def test_late_machine_is_waited_for(self):
        import threading, time
        from collections import OrderedDict
        import torch
        import coordinator, wire
        c = coordinator.Coordinator.__new__(coordinator.Coordinator)
        c.lock, c.machines, c.seen, c.late = threading.Lock(), {}, OrderedDict(), {}
        c.weights, c.round, c.published_at = np.zeros(4, np.float32), 100, {100: time.time()}
        msg = {"user": "slow", "machine": "a" * 32, "result_id": "b" * 32, "base_round": 90, "timesteps": 600_000,
               "seconds": 80.0, "return_std": 1.0, "reward": 0.0, "delta": torch.zeros(4)}
        self.assertEqual(c._active_machines(), 0)
        with self.assertRaisesRegex(coordinator.Rejected, "too old: 10"):
            c.accept(wire.dump(msg))
        self.assertEqual(c._active_machines(), 1)
        c.machines["a" * 32] = {"blocked": True}
        self.assertEqual(c._active_machines(), 0)


if __name__ == "__main__":
    unittest.main()
