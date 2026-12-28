import unittest

from rollout_app import Rule, evaluate


class PublicContract(unittest.TestCase):
    def test_repeatable(self) -> None:
        rule = Rule("search", 50)
        self.assertEqual(evaluate(rule, "user", {}), evaluate(rule, "user", {}))
