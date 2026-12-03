# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************
"""Gates shared by the zentorch SDPA patches."""

from __future__ import annotations

import os

import torch

from zentorch._utils import zentorch_sdpa_supports_dtype  # noqa: F401

__all__ = ["zentorch_sdpa_enabled", "zentorch_sdpa_supports_dtype"]


def zentorch_sdpa_enabled(op_name: str = "zentorch_sdpa") -> bool:
    """False when ``ZENTORCH_SDPA=0`` opts out or ``op_name`` is unregistered."""
    if os.environ.get("ZENTORCH_SDPA", "1") == "0":
        return False
    return hasattr(torch.ops.zentorch, op_name)
