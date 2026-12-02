"""Family registry: family id -> DesignEnv class. The trained families (T1-T4,
session dopt-families) register here with the same interface."""

from __future__ import annotations

from typing import Callable, Dict

from ..env import DesignEnv

FAMILIES: Dict[str, Callable[[], DesignEnv]] = {}


def register(name: str, factory: Callable[[], DesignEnv]):
    FAMILIES[name] = factory


def make_env(family: str) -> DesignEnv:
    if family not in FAMILIES:
        raise KeyError(f"unknown family {family}; registered: {sorted(FAMILIES)}")
    return FAMILIES[family]()


from .toy_truss2d import ToyTruss2DEnv  # noqa: E402

register("toy_truss2d", ToyTruss2DEnv)
