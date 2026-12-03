"""Explicit user-supplied Python provider loader."""

from __future__ import annotations

import importlib
import os
from typing import Any


def provider_from_module() -> Any:
    target = os.getenv("REASONTREE_PROVIDER_MODULE", "").strip()
    if not target or ":" not in target:
        raise ValueError("REASONTREE_PROVIDER_MODULE must be 'trusted_module:factory_or_object'")
    module_name, attribute = target.split(":", 1)
    module = importlib.import_module(module_name)
    value = getattr(module, attribute)
    provider = value() if callable(value) else value
    if not callable(getattr(provider, "propose", None)):
        raise TypeError("custom provider must implement propose(task, node, limit, temperature, seed)")
    if not getattr(provider, "name", None) or not getattr(provider, "model_name", None):
        raise TypeError("custom provider must define non-empty name and model_name attributes")
    return provider
