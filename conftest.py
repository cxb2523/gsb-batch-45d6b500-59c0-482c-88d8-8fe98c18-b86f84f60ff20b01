"""Pytest configuration shared by the whole test suite.

Two host-level shims are needed on Windows CI/dev boxes:

1. ``torch.compile`` (used by ``RqVae.forward``) dispatches to TorchInductor,
   which requires an MSVC ``cl.exe`` toolchain that is not always installed.
   Dynamo's own kill-switch makes the decorated call eager without touching
   production code paths.

2. ``fcntl.flock`` is POSIX-only but imported unconditionally by a few Amazon
   dataset adapters. Tests never contend on the cache lock, so a no-op module is
   sufficient; Linux/macOS keeps the real implementation.
"""
import os
import sys
import types

if sys.platform == "win32":  # pragma: no branch - exercised on Windows CI
    # torch.compile (used by RqVae.forward) dispatches to TorchInductor,
    # which needs an MSVC cl.exe toolchain that Windows CI boxes often lack.
    # Must be set before torch dynamo is initialized by any test import.
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

    try:
        import fcntl  # noqa: F401
    except ModuleNotFoundError:
        fcntl_stub = types.ModuleType("fcntl")
        fcntl_stub.LOCK_EX = 2
        fcntl_stub.LOCK_NB = 4
        fcntl_stub.LOCK_UN = 8
        fcntl_stub.flock = lambda *args, **kwargs: 0
        fcntl_stub.lockf = lambda *args, **kwargs: 0
        sys.modules.setdefault("fcntl", fcntl_stub)
