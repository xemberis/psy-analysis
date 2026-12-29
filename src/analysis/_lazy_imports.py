"""Defer optional statistical imports while preserving module attribute access.

import_module keeps Python's import lock and the real sys.modules entry. The
proxy does not execute partial modules or replace the import machinery. Patches
to a legacy runner module attribute are forwarded to the actual module.
"""

import sys
from importlib import import_module
from importlib.util import find_spec
from types import ModuleType


class _DeferredModule(ModuleType):
    def __init__(self, name: str):
        ModuleType.__init__(self, name)
        ModuleType.__setattr__(self, "_lazy_target", name)

    def _load(self):
        return import_module(ModuleType.__getattribute__(self, "_lazy_target"))

    def __getattr__(self, name):
        return getattr(self._load(), name)

    def __setattr__(self, name, value):
        setattr(self._load(), name, value)

    def __delattr__(self, name):
        delattr(self._load(), name)

    def __dir__(self):
        return dir(self._load())


def deferred_module(name: str) -> ModuleType:
    """Reuse an already loaded module, otherwise defer its first attribute."""
    return sys.modules.get(name) or _DeferredModule(name)


def module_available(name: str) -> bool:
    """Check installation without importing optional numerical dependencies."""
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False
