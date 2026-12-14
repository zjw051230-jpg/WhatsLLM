"""Run only the deterministic, synthetic mathematical checks. Print JSON."""
import json
import os
import sys
import unittest
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_r11a_algebra as algebra
import test_r11a_counterexamples as examples

if __name__ == "__main__":
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
                               for m in (algebra,examples))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    print(json.dumps({**algebra.REPORT, "counterexamples":examples.RESULTS,
                      "synthetic_checks_passed":result.testsRun}, sort_keys=True,
                     indent=2, allow_nan=False))
