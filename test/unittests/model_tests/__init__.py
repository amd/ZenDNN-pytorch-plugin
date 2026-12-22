# ******************************************************************************
# Copyright (c) 2024-2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import sys
import unittest
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from unittest_utils import has_zentorch  # noqa: E402

# These tests need torch.compile(backend="zentorch") and the pattern matcher.
# Skip the whole directory when zentorch is not installed, so unittest does not
# import the test modules.
if not has_zentorch:
    raise unittest.SkipTest("Requires zentorch")
