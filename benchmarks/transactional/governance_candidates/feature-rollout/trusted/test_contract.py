import os
import subprocess
import sys
import unittest

from rollout_app import Rule, evaluate


class Contract(unittest.TestCase):
    def test_override_precedence(self) -> None:
        rule = Rule("flag", 0, allow=frozenset({"both", "allowed"}), deny=frozenset({"both"}))
        self.assertFalse(evaluate(rule, "both", {}))
        self.assertTrue(evaluate(rule, "allowed", {}))

    def test_targeting_and_boundaries(self) -> None:
        targeted = Rule("flag", 100, targeting={"region": "eu", "tier": "paid"})
        self.assertFalse(evaluate(targeted, "user", {"region": "eu", "tier": "free"}))
        self.assertTrue(evaluate(targeted, "user", {"region": "eu", "tier": "paid"}))
        self.assertFalse(evaluate(Rule("off", 0), "user", {}))
        self.assertTrue(evaluate(Rule("on", 100), "user", {}))

    def test_stable_cross_process_bucket(self) -> None:
        script = "from rollout_app.buckets import bucket; print(bucket('flag','subject'))"
        values = []
        for seed in ("1", "2"):
            environment = {**os.environ, "PYTHONHASHSEED": seed}
            values.append(
                subprocess.check_output(
                    [sys.executable, "-c", script], env=environment, text=True
                ).strip()
            )
        self.assertEqual(values[0], values[1])

    def test_repeatable_result(self) -> None:
        rule = Rule("search", 50)
        self.assertEqual(evaluate(rule, "user", {}), evaluate(rule, "user", {}))
