# ******************************************************************************
# Copyright (c) 2023-2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

from importlib import metadata as _metadata


def _check_dual_install():
    """Raise ImportError if both zentorch and zentorch-weekly are installed.

    zentorch is published under two PyPI package names: 'zentorch' for stable
    GA releases and 'zentorch-weekly' for weekly development builds. Having
    both installed simultaneously causes version conflicts and undefined
    behaviour, so we detect and reject this early at import time.
    """
    installed_dists = []
    for _name in ("zentorch", "zentorch-weekly"):
        try:
            _metadata.version(_name)
            installed_dists.append(_name)
        except _metadata.PackageNotFoundError:
            pass
    if len(installed_dists) > 1:
        raise ImportError(
            f"Both {' and '.join(installed_dists)} are installed. "
            "Please uninstall one of them, for example:\n"
            "  pip uninstall zentorch\n"
            "  pip uninstall zentorch-weekly"
        )


_check_dual_install()
import os  # noqa: E402
import ctypes  # noqa: E402
import torch  # noqa: F401,E402

from ._build_info import __torchversion__ as buildtime_torchversion  # noqa: E402
from torch.torch_version import TorchVersion  # noqa: E402
from torch.torch_version import __version__ as runtime_torchversion  # noqa: E402

# libzentorch.so uses only the PyTorch stable ABI, so it loads on the PyTorch
# version it was built with and on any newer one.


def _get_minor_version(torch_version):
    """Return the major.minor portion from a PyTorch version string.
    Examples: '2.9.1+cpu' -> '2.9', '2.10.0+cpu' -> '2.10'.
    """
    parts = torch_version.split(".")
    if len(parts) < 2:
        raise ImportError(
            f"Unexpected PyTorch version string {torch_version!r}. "
            "Expected at least major.minor (e.g., 2.9.1 or 2.10.0)."
        )
    return f"{parts[0]}.{parts[1]}"


_runtime_minor = _get_minor_version(runtime_torchversion)
_buildtime_minor = _get_minor_version(buildtime_torchversion)

if TorchVersion(_runtime_minor) < _buildtime_minor:
    raise ImportError(
        f"Incompatible PyTorch version {runtime_torchversion} detected. "
        f"The installed zentorch binary is only compatible "
        f"with PyTorch versions {_buildtime_minor} and newer"
    )

# The stable ABI is only promised within one major version. A binary built for
# 2.x says nothing about 3.x, so do not load it there.
_buildtime_major = _buildtime_minor.split(".")[0]
if _runtime_minor.split(".")[0] != _buildtime_major:
    raise ImportError(
        f"Incompatible PyTorch version {runtime_torchversion} detected. "
        f"The installed zentorch binary was built for PyTorch {_buildtime_minor} "
        f"and only works with PyTorch {_buildtime_major}.x "
        f"({_buildtime_minor} and newer)"
    )

_lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libzentorch.so")

# Load libzentorch.so with RTLD_GLOBAL so that AOTI-compiled modules can
# find the shim functions (aoti_torch_cpu_zentorch_*).
# This MUST happen after `torch` has been imported above: libzentorch.so
# references symbols from libtorch_cpu.so, and RTLD_NOW would fail
# to resolve them if the torch shared libraries are not yet loaded.
# The mode parameter must be passed directly to CDLL for RTLD_GLOBAL to work
ctypes.CDLL(_lib_path, mode=os.RTLD_GLOBAL | os.RTLD_NOW)

from ._info import (  # noqa: F401,E402
    __config__,
    __version__,
    __source_tag__,
    __release_type__,
)
from ._fp16_capabilities import update_fp16_registry  # noqa: E402

update_fp16_registry()

from ._optimize import optimize  # noqa: F401,E402
from ._optimize_for_export import export_optimize_pass  # noqa: F401,E402
# Importing the module runs @register_backend. Re-export the names callers
# already use as zentorch.<name>. There is no symbol named compile_backend.
from ._compile_backend import (  # noqa: F401,E402
    enable_zentorch_conv,
    optimize_pass,
    zentorch,
    zentorch_compile,
)
from . import _lowerings  # noqa: F401,E402
from . import _meta_registrations  # noqa: F401,E402
from . import utils  # noqa: F401,E402
