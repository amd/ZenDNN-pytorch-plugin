# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import importlib.util

VLLM_AVAILABLE = importlib.util.find_spec("vllm") is not None

if VLLM_AVAILABLE:
    import vllm
else:
    vllm = None
