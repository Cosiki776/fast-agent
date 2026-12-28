import unittest

from planner_app import Step, build_plan


class PublicContract(unittest.TestCase):
    def test_simple_chain(self) -> None:
        self.assertEqual(
            build_plan([Step("build"), Step("test", ("build",)), Step("ship", ("test",))]),
            ["build", "test", "ship"],
        )
