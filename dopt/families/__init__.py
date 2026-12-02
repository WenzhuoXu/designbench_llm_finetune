"""Registry of the four trained families (spec_v1.md section 1).

    from dopt.families import get_env, make_problem
    env = get_env("T2_airfoil"); env.load(record)
    rec = make_problem("T4_thermal", index=3)
"""

from __future__ import annotations

import importlib
from typing import Dict

FAMILIES: Dict[str, str] = {
    "T1_analog": "dopt.families.t1_analog.env",
    "T2_airfoil": "dopt.families.t2_airfoil.env",
    "T3_frame": "dopt.families.t3_frame.env",
    "T4_thermal": "dopt.families.t4_thermal.env",
}
_ENV_CLASS = {"T1_analog": "AnalogEnv", "T2_airfoil": "AirfoilEnv", "T3_frame": "FrameEnv",
              "T4_thermal": "ThermalEnv"}
ALIASES = {"T1": "T1_analog", "T2": "T2_airfoil", "T3": "T3_frame", "T4": "T4_thermal"}


def _mod(family: str):
    family = ALIASES.get(family, family)
    return importlib.import_module(FAMILIES[family]), family


def get_env(family: str):
    m, fam = _mod(family)
    return getattr(m, _ENV_CLASS[fam])()


def make_problem(family: str, index: int, **kw) -> dict:
    m, _ = _mod(family)
    return m.make_problem(index, **kw)


def load_env(record: dict):
    env = get_env(record["family"])
    env.load(record)
    return env
