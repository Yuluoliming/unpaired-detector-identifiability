"""Time every test in tests/ (read-only measurement; writes only logs/cleanup/test_times.json).

Run from anywhere:  conda run -n cms python logs/cleanup/time_tests.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path[0:0] = [r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus", r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\env", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus\experiments", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus", r"C:\Users\AhrixMarin\Desktop\otus_program\src\otus", r"C:\Users\AhrixMarin\Desktop\otus_program\tests"]

OUT = Path(__file__).resolve().parent / "test_times.json"


class TimingResult(unittest.TestResult):
    def __init__(self, stream=None, descriptions=True, verbosity=1):
        super().__init__(stream=stream, descriptions=descriptions, verbosity=verbosity)
        self.times = []
        self._t0 = None

    def startTest(self, test):
        self._t0 = time.perf_counter()
        super().startTest(test)

    def stopTest(self, test):
        dt = time.perf_counter() - self._t0
        self.times.append(
            {
                "id": test.id(),
                "class": test.__class__.__name__,
                "seconds": round(dt, 4),
            }
        )
        super().stopTest(test)


def main() -> int:
    loader = unittest.TestLoader()
    # top_level_dir defaults to the start dir; tests/ has no __init__.py, and the
    # documented command is `python -m unittest discover -s tests -v` from the root.
    suite = loader.discover(str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\tests\otus")), pattern="test_*.py")
    runner = unittest.TextTestRunner(
        stream=open(os.devnull, "w", encoding="utf-8"),
        verbosity=0,
        resultclass=TimingResult,
    )
    t0 = time.perf_counter()
    result = runner.run(suite)
    total = time.perf_counter() - t0
    payload = {
        "total_seconds": round(total, 3),
        "tests_run": result.testsRun,
        "skipped": [t.id() for t, _ in result.skipped],
        "failures": [t.id() for t, _ in result.failures],
        "errors": [t.id() for t, _ in result.errors],
        "tests": sorted(result.times, key=lambda r: -r["seconds"]),
    }
    OUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(
        f"ran {result.testsRun} tests in {total:.1f}s; "
        f"failures={len(result.failures)} errors={len(result.errors)} "
        f"skipped={len(result.skipped)}"
    )
    print(f"wrote {OUT}")
    top = sorted(result.times, key=lambda r: -r["seconds"])[:25]
    for row in top:
        print(f"{row['seconds']:8.3f}s  {row['id']}")
    return 0 if not (result.failures or result.errors) else 1


if __name__ == "__main__":
    raise SystemExit(main())
