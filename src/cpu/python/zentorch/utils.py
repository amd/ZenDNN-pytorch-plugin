# ******************************************************************************
# Copyright (c) 2023-2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import torch


def thread_bind(core_ids):
    """Bind threads to specified CPU cores.

    Args:
        core_ids (List[int]): A list of core IDs to bind threads to.
    """
    torch.ops.zentorch.zentorch_thread_bind(list(core_ids))
