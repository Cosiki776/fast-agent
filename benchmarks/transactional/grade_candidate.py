"""Trusted unittest launcher. Run in a fresh interpreter, outside Agent history."""

from __future__ import annotations

import argparse
import json
import sys
import unittest
from pathlib import Path


class RecordedResult(unittest.TestResult):
    executed: list[str]

    def startTest(self, test: unittest.TestCase) -> None:
        if self.testsRun == 0:
            self.executed = []
        self.executed.append(test.id())
        super().startTest(test)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--tests", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.workspace.resolve()))
    suite = unittest.defaultTestLoader.discover(str(args.tests.resolve()))
    result = RecordedResult()
    suite.run(result)
    for test, traceback in result.failures + result.errors:
        print(test.id(), traceback, file=sys.stderr)
    args.report.write_text(
        json.dumps(
            {
                "executed": result.executed if result.testsRun else [],
                "passed": result.wasSuccessful(),
                "skipped": len(result.skipped),
                "expected_failures": len(result.expectedFailures),
                "failed": [test.id() for test, _ in result.failures + result.errors],
            }
        ),
        encoding="utf-8",
    )
    raise SystemExit(0 if result.wasSuccessful() and result.testsRun else 1)


if __name__ == "__main__":
    main()
