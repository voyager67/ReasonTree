"""Explicit registry and entry-point discovery for trusted domain plugins."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any, Literal, overload

from reasontree.tasks.base import ReasoningTask

DomainFactory = Callable[[dict[str, Any]], ReasoningTask]
_NAME = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")


@dataclass(frozen=True, slots=True)
class DomainPluginInfo:
    name: str
    description: str
    source: str
    builtin: bool = False


_REGISTRY: dict[str, tuple[DomainFactory, DomainPluginInfo]] = {}
_BUILTIN_DOMAIN_NAMES = {
    "game24", "sudoku", "numbrix", "arithmetic", "algebraic_identity",
    "linear_system", "propositional_logic", "python_code", "sandboxed_python",
    "scientific_evidence",
}
_DISCOVERY_DONE = False
_DISCOVERY_ERRORS: list[str] = []


def register_domain(
    name: str,
    factory: DomainFactory,
    *,
    description: str = "Third-party ReasonTree domain plugin.",
    source: str = "runtime",
    builtin: bool = False,
) -> None:
    """Register a task factory. Registration executes trusted Python; never register untrusted code."""
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("domain plugin names must match [a-z][a-z0-9_-]{1,63}")
    if name in _BUILTIN_DOMAIN_NAMES:
        raise ValueError(f"domain plugin '{name}' conflicts with a built-in domain")
    if not callable(factory):
        raise TypeError("domain plugin factory must be callable")
    if name in _REGISTRY:
        raise ValueError(f"domain plugin '{name}' is already registered")
    _REGISTRY[name] = (
        factory,
        DomainPluginInfo(name, str(description)[:300], str(source)[:300], builtin),
    )


def discover_domain_plugins(*, force: bool = False) -> list[DomainPluginInfo]:
    """Load entry points from ``reasontree.domains`` (trusted installed Python packages)."""
    global _DISCOVERY_DONE
    if _DISCOVERY_DONE and not force:
        return list_domain_plugins()
    _DISCOVERY_ERRORS.clear()
    discovered = entry_points()
    selected = discovered.select(group="reasontree.domains")
    for point in selected:
        if point.name in _REGISTRY:
            continue
        try:
            factory = point.load()
            register_domain(
                point.name,
                factory,
                description=getattr(factory, "description", "Installed ReasonTree domain plugin."),
                source=f"entry-point:{point.value}",
            )
        except Exception as exc:
            _DISCOVERY_ERRORS.append(f"{point.name}: {type(exc).__name__}: {exc}")
    _DISCOVERY_DONE = True
    return list_domain_plugins()


@overload
def list_domain_plugins(*, include_errors: Literal[False] = False) -> list[DomainPluginInfo]: ...


@overload
def list_domain_plugins(*, include_errors: Literal[True]) -> dict[str, Any]: ...


def list_domain_plugins(*, include_errors: bool = False) -> list[DomainPluginInfo] | dict[str, Any]:
    plugins = sorted((info for _, info in _REGISTRY.values()), key=lambda item: item.name)
    if include_errors:
        return {"plugins": plugins, "discovery_errors": list(_DISCOVERY_ERRORS)}
    return plugins


def resolve_domain(name: str) -> DomainFactory | None:
    item = _REGISTRY.get(name)
    return item[0] if item else None
