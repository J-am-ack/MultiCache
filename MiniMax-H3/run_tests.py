"""Run CPU correctness tests; native-helper tests skip without SGLang."""
import os
from pathlib import Path
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
root = Path(__file__).resolve().parent
for directory in (root, root / "cache", root / "calibration"):
    sys.path.insert(0, str(directory))
suite = unittest.defaultTestLoader.discover(str(root / "tests"))
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(not result.wasSuccessful())
