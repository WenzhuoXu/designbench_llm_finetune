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


# ── trained families T1-T4 (session dopt-families) ──────────────────────────
import importlib  # noqa: E402

TRAINED = {
    "T1_analog": ("dopt.families.t1_analog.env", "AnalogEnv"),
    "T2_airfoil": ("dopt.families.t2_airfoil.env", "AirfoilEnv"),
    "T3_frame": ("dopt.families.t3_frame.env", "FrameEnv"),
    "T4_thermal": ("dopt.families.t4_thermal_r2.env", "ThermalEnvR2"),   # lab27 r5: v4.2 solver of record rev2 (stdeval package t4_thermal_r2, as harness_v42)
    # published airfoil statement (Adler-Gray-Martins / CMPLXFOIL bounds); replaces v4 T2 (coordinator 12-12)
    "T2pub_airfoil": ("dopt.families.t2pub_airfoil.env", "PubAirfoilEnv"),
    # AnalogGym amplifiers as published (Eq. 3 / Eq. 5 / Eq. 7, Table 6 loads); replaces v4 T1 (coordinator 12-13)
    "T1pub_analog": ("dopt.families.t1pub_analog.env", "PubAnalogEnv"),
}
ALIASES = {"T1": "T1_analog", "T2": "T2_airfoil", "T3": "T3_frame", "T4": "T4_thermal",
           "T2pub": "T2pub_airfoil", "T1pub": "T1pub_analog"}


def _lazy(mod: str, cls: str) -> Callable[[], DesignEnv]:
    def factory() -> DesignEnv:
        return getattr(importlib.import_module(mod), cls)()
    return factory


for _name, (_mod, _cls) in TRAINED.items():
    register(_name, _lazy(_mod, _cls))
    register(_name.split("_")[0], _lazy(_mod, _cls))      # spec ids T1..T4 (records carry these)


# ── held-out simulators (evaluation only; spec_v1 §1 split i) ───────────────
register("engibench_beams2d", _lazy("dopt.families.engibench2d", "Beams2D"))
register("engibench_heatconduction2d", _lazy("dopt.families.engibench2d", "HeatConduction2D"))


def make_problem(family: str, index: int, **kw) -> dict:
    """Problem record (spec_v1 §2) from a trained family's generator."""
    family = ALIASES.get(family, family)
    return importlib.import_module(TRAINED[family][0]).make_problem(index, **kw)


def family_of(name: str) -> str:
    """Spec family id (T1..T4) for a registry or record name."""
    return ALIASES.get(name, name).split("_")[0]


def load_env(record: dict) -> DesignEnv:
    env = make_env(record["family"])
    env.load(record)
    return env
