"""Untouched OOD Physics manifest builder and dimensional/symbolic grader (Phase 4A/4C).

Frozen OOD Physics Suite (160 English text-only, single-answer problems):
  - UGPhysics: 104 problems = 8 per topic x 13 English university physics topics
    (4 NV + 4 EX where available; GeometricalOptics 6 NV + 2 EX), excluding any
    figure/diagram-dependent or multi-answer questions.
  - OlympiadBench (OE_TO_physics_en_COMP): 56 text-only competition physics
    problems balanced across 5 subfields (Mechanics 13, Electromagnetism 12,
    Thermodynamics 12, Modern Physics 12, Optics 7), preserving physical-constant
    contexts, requested units, and problem-specific numerical tolerances.

Grader Contract (validated strictly on synthetic unit tests before any model run):
  1. Truncated, empty, or unboxed/malformed outputs always score False.
  2. Dimensional & SI unit engine represents units as (scale_to_SI, [M, L, T, I, Theta, N, J]):
     - Equivalent units with matching dimensions convert cleanly to SI (e.g., 9.8 m/s^2 == 980 cm/s^2,
       1 eV == 1.602176634e-19 J, 36 km/h == 10 m/s, 180 deg == pi rad).
     - Mismatched dimensions are STRICTLY rejected (e.g., 9.8 m/s != 9.8 m/s^2, 10 J != 10 W).
     - If gold carries a unit (via boxed text or metadata) and prediction is a pure number
       without a unit inside \\boxed{}, numeric comparison runs in gold's stated unit (recorded
       with pred_unit_omitted=True for auditability).
     - If gold is dimensionless and prediction attaches a physical unit, reject as wrong_dimensions.
  3. Numerical tolerance (physics_grader_v1.1): uses explicit benchmark error tolerance when
     provided (in gold's stated unit), otherwise pure relative tolerance rel_tol=1e-2 (1% physics
     rounding tolerance referenced to |gold|) for all non-zero quantities. An absolute tolerance
     floor (zero_abs_tol=1e-12 in gold's unit) is applied ONLY when gold == 0 (never post-SI to
     non-zero quantities, preventing 1e-9 floors from swamping pF/nm/nC/eV/fm scales).
  4. Multi-quantity handling: comma/semicolon-separated tuple answers verified element-wise in order;
     arity mismatch is rejected.
  5. Symbolic equivalence: normalized LaTeX verified via math_verify + SymPy fallback under timeout.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rlvr.verifier import _VerifierTimeout, _alarm_timeout, extract_answer_diagnostics

PHYSICS_GRADER_VERSION = "physics_grader_v1.1"

UGPHYSICS_TOPICS: tuple[str, ...] = (
    "AtomicPhysics",
    "ClassicalElectromagnetism",
    "ClassicalMechanics",
    "Electrodynamics",
    "GeometricalOptics",
    "QuantumMechanics",
    "Relativity",
    "SemiconductorPhysics",
    "Solid-StatePhysics",
    "StatisticalMechanics",
    "TheoreticalMechanics",
    "Thermodynamics",
    "WaveOptics",
)

OLYMPIAD_SUBFIELD_QUOTAS: dict[str, tuple[int, int]] = {
    # subfield -> (target_numerical, target_expression) summing to 56
    "Mechanics": (7, 6),
    "Electromagnetism": (6, 6),
    "Thermodynamics": (6, 6),
    "Modern Physics": (6, 6),
    "Optics": (6, 1),
}

_FIG_DEP_RE = re.compile(
    r"(\\includegraphics|as shown in (?:the )?(?:fig|figure|diagram|picture|graph)|"
    r"see (?:the )?(?:fig|figure|diagram)|shown (?:below|above)|in the (?:fig|figure|diagram)|"
    r"accompanying (?:fig|figure|diagram)|given (?:fig|figure|diagram)|\bfig\.\s*\d)",
    re.IGNORECASE,
)

# Dimensions: (M, L, T, I, Theta, N, J)
Dim = tuple[int, int, int, int, int, int, int]
DIM_ZERO: Dim = (0, 0, 0, 0, 0, 0, 0)

# Base and derived SI unit registry: symbol -> (scale_to_SI, dims)
_UNIT_TABLE: dict[str, tuple[float, Dim]] = {
    # Dimensionless / angle / percent
    "%": (1e-2, DIM_ZERO),
    "percent": (1e-2, DIM_ZERO),
    "rad": (1.0, DIM_ZERO),
    "radian": (1.0, DIM_ZERO),
    "radians": (1.0, DIM_ZERO),
    "deg": (math.pi / 180.0, DIM_ZERO),
    "degree": (math.pi / 180.0, DIM_ZERO),
    "degrees": (math.pi / 180.0, DIM_ZERO),
    "°": (math.pi / 180.0, DIM_ZERO),
    # Length (L)
    "m": (1.0, (0, 1, 0, 0, 0, 0, 0)),
    "meter": (1.0, (0, 1, 0, 0, 0, 0, 0)),
    "meters": (1.0, (0, 1, 0, 0, 0, 0, 0)),
    "metre": (1.0, (0, 1, 0, 0, 0, 0, 0)),
    "metres": (1.0, (0, 1, 0, 0, 0, 0, 0)),
    "km": (1e3, (0, 1, 0, 0, 0, 0, 0)),
    "cm": (1e-2, (0, 1, 0, 0, 0, 0, 0)),
    "mm": (1e-3, (0, 1, 0, 0, 0, 0, 0)),
    "um": (1e-6, (0, 1, 0, 0, 0, 0, 0)),
    "μm": (1e-6, (0, 1, 0, 0, 0, 0, 0)),
    "nm": (1e-9, (0, 1, 0, 0, 0, 0, 0)),
    "pm": (1e-12, (0, 1, 0, 0, 0, 0, 0)),
    "fm": (1e-15, (0, 1, 0, 0, 0, 0, 0)),
    "angstrom": (1e-10, (0, 1, 0, 0, 0, 0, 0)),
    "Å": (1e-10, (0, 1, 0, 0, 0, 0, 0)),
    "au": (1.495978707e11, (0, 1, 0, 0, 0, 0, 0)),
    "ly": (9.4607304725808e15, (0, 1, 0, 0, 0, 0, 0)),
    "light-year": (9.4607304725808e15, (0, 1, 0, 0, 0, 0, 0)),
    "light-years": (9.4607304725808e15, (0, 1, 0, 0, 0, 0, 0)),
    "pc": (3.0856775814913673e16, (0, 1, 0, 0, 0, 0, 0)),
    # Volume (L^3)
    "L": (1e-3, (0, 3, 0, 0, 0, 0, 0)),
    "mL": (1e-6, (0, 3, 0, 0, 0, 0, 0)),
    "liter": (1e-3, (0, 3, 0, 0, 0, 0, 0)),
    "liters": (1e-3, (0, 3, 0, 0, 0, 0, 0)),
    # Mass (M)
    "kg": (1.0, (1, 0, 0, 0, 0, 0, 0)),
    "g": (1e-3, (1, 0, 0, 0, 0, 0, 0)),
    "mg": (1e-6, (1, 0, 0, 0, 0, 0, 0)),
    "ug": (1e-9, (1, 0, 0, 0, 0, 0, 0)),
    "μg": (1e-9, (1, 0, 0, 0, 0, 0, 0)),
    "tonne": (1e3, (1, 0, 0, 0, 0, 0, 0)),
    "amu": (1.66053906660e-27, (1, 0, 0, 0, 0, 0, 0)),
    # Time (T)
    "s": (1.0, (0, 0, 1, 0, 0, 0, 0)),
    "sec": (1.0, (0, 0, 1, 0, 0, 0, 0)),
    "second": (1.0, (0, 0, 1, 0, 0, 0, 0)),
    "seconds": (1.0, (0, 0, 1, 0, 0, 0, 0)),
    "ms": (1e-3, (0, 0, 1, 0, 0, 0, 0)),
    "us": (1e-6, (0, 0, 1, 0, 0, 0, 0)),
    "μs": (1e-6, (0, 0, 1, 0, 0, 0, 0)),
    "ns": (1e-9, (0, 0, 1, 0, 0, 0, 0)),
    "ps": (1e-12, (0, 0, 1, 0, 0, 0, 0)),
    "fs": (1e-15, (0, 0, 1, 0, 0, 0, 0)),
    "min": (60.0, (0, 0, 1, 0, 0, 0, 0)),
    "minute": (60.0, (0, 0, 1, 0, 0, 0, 0)),
    "minutes": (60.0, (0, 0, 1, 0, 0, 0, 0)),
    "h": (3600.0, (0, 0, 1, 0, 0, 0, 0)),
    "hr": (3600.0, (0, 0, 1, 0, 0, 0, 0)),
    "hour": (3600.0, (0, 0, 1, 0, 0, 0, 0)),
    "hours": (3600.0, (0, 0, 1, 0, 0, 0, 0)),
    "day": (86400.0, (0, 0, 1, 0, 0, 0, 0)),
    "days": (86400.0, (0, 0, 1, 0, 0, 0, 0)),
    "yr": (365.25 * 86400.0, (0, 0, 1, 0, 0, 0, 0)),
    "year": (365.25 * 86400.0, (0, 0, 1, 0, 0, 0, 0)),
    "years": (365.25 * 86400.0, (0, 0, 1, 0, 0, 0, 0)),
    # Frequency (T^-1)
    "Hz": (1.0, (0, 0, -1, 0, 0, 0, 0)),
    "kHz": (1e3, (0, 0, -1, 0, 0, 0, 0)),
    "MHz": (1e6, (0, 0, -1, 0, 0, 0, 0)),
    "GHz": (1e9, (0, 0, -1, 0, 0, 0, 0)),
    "THz": (1e12, (0, 0, -1, 0, 0, 0, 0)),
    # Force (M L T^-2)
    "N": (1.0, (1, 1, -2, 0, 0, 0, 0)),
    "kN": (1e3, (1, 1, -2, 0, 0, 0, 0)),
    "mN": (1e-3, (1, 1, -2, 0, 0, 0, 0)),
    "uN": (1e-6, (1, 1, -2, 0, 0, 0, 0)),
    "dyn": (1e-5, (1, 1, -2, 0, 0, 0, 0)),
    # Energy (M L^2 T^-2)
    "J": (1.0, (1, 2, -2, 0, 0, 0, 0)),
    "joule": (1.0, (1, 2, -2, 0, 0, 0, 0)),
    "joules": (1.0, (1, 2, -2, 0, 0, 0, 0)),
    "kJ": (1e3, (1, 2, -2, 0, 0, 0, 0)),
    "MJ": (1e6, (1, 2, -2, 0, 0, 0, 0)),
    "mJ": (1e-3, (1, 2, -2, 0, 0, 0, 0)),
    "erg": (1e-7, (1, 2, -2, 0, 0, 0, 0)),
    "cal": (4.184, (1, 2, -2, 0, 0, 0, 0)),
    "kcal": (4184.0, (1, 2, -2, 0, 0, 0, 0)),
    "eV": (1.602176634e-19, (1, 2, -2, 0, 0, 0, 0)),
    "meV": (1.602176634e-22, (1, 2, -2, 0, 0, 0, 0)),
    "keV": (1.602176634e-16, (1, 2, -2, 0, 0, 0, 0)),
    "MeV": (1.602176634e-13, (1, 2, -2, 0, 0, 0, 0)),
    "GeV": (1.602176634e-10, (1, 2, -2, 0, 0, 0, 0)),
    "TeV": (1.602176634e-7, (1, 2, -2, 0, 0, 0, 0)),
    # Power (M L^2 T^-3)
    "W": (1.0, (1, 2, -3, 0, 0, 0, 0)),
    "kW": (1e3, (1, 2, -3, 0, 0, 0, 0)),
    "MW": (1e6, (1, 2, -3, 0, 0, 0, 0)),
    "GW": (1e9, (1, 2, -3, 0, 0, 0, 0)),
    "mW": (1e-3, (1, 2, -3, 0, 0, 0, 0)),
    "uW": (1e-6, (1, 2, -3, 0, 0, 0, 0)),
    # Pressure (M L^-1 T^-2)
    "Pa": (1.0, (1, -1, -2, 0, 0, 0, 0)),
    "kPa": (1e3, (1, -1, -2, 0, 0, 0, 0)),
    "MPa": (1e6, (1, -1, -2, 0, 0, 0, 0)),
    "GPa": (1e9, (1, -1, -2, 0, 0, 0, 0)),
    "bar": (1e5, (1, -1, -2, 0, 0, 0, 0)),
    "mbar": (1e2, (1, -1, -2, 0, 0, 0, 0)),
    "atm": (101325.0, (1, -1, -2, 0, 0, 0, 0)),
    "Torr": (101325.0 / 760.0, (1, -1, -2, 0, 0, 0, 0)),
    "mmHg": (101325.0 / 760.0, (1, -1, -2, 0, 0, 0, 0)),
    # Temperature (Theta)
    "K": (1.0, (0, 0, 0, 0, 1, 0, 0)),
    "mK": (1e-3, (0, 0, 0, 0, 1, 0, 0)),
    # Electric current (I) & charge (I T)
    "A": (1.0, (0, 0, 0, 1, 0, 0, 0)),
    "mA": (1e-3, (0, 0, 0, 1, 0, 0, 0)),
    "uA": (1e-6, (0, 0, 0, 1, 0, 0, 0)),
    "μA": (1e-6, (0, 0, 0, 1, 0, 0, 0)),
    "C": (1.0, (0, 0, 1, 1, 0, 0, 0)),
    "mC": (1e-3, (0, 0, 1, 1, 0, 0, 0)),
    "uC": (1e-6, (0, 0, 1, 1, 0, 0, 0)),
    "μC": (1e-6, (0, 0, 1, 1, 0, 0, 0)),
    "nC": (1e-9, (0, 0, 1, 1, 0, 0, 0)),
    "pC": (1e-12, (0, 0, 1, 1, 0, 0, 0)),
    # Voltage (M L^2 T^-3 I^-1)
    "V": (1.0, (1, 2, -3, -1, 0, 0, 0)),
    "kV": (1e3, (1, 2, -3, -1, 0, 0, 0)),
    "MV": (1e6, (1, 2, -3, -1, 0, 0, 0)),
    "mV": (1e-3, (1, 2, -3, -1, 0, 0, 0)),
    # Resistance (M L^2 T^-3 I^-2)
    "Ohm": (1.0, (1, 2, -3, -2, 0, 0, 0)),
    "Ω": (1.0, (1, 2, -3, -2, 0, 0, 0)),
    "kΩ": (1e3, (1, 2, -3, -2, 0, 0, 0)),
    "MΩ": (1e6, (1, 2, -3, -2, 0, 0, 0)),
    "kOhm": (1e3, (1, 2, -3, -2, 0, 0, 0)),
    # Capacitance (M^-1 L^-2 T^4 I^2)
    "F": (1.0, (-1, -2, 4, 2, 0, 0, 0)),
    "mF": (1e-3, (-1, -2, 4, 2, 0, 0, 0)),
    "uF": (1e-6, (-1, -2, 4, 2, 0, 0, 0)),
    "μF": (1e-6, (-1, -2, 4, 2, 0, 0, 0)),
    "nF": (1e-9, (-1, -2, 4, 2, 0, 0, 0)),
    "pF": (1e-12, (-1, -2, 4, 2, 0, 0, 0)),
    # Inductance (M L^2 T^-2 I^-2)
    "H": (1.0, (1, 2, -2, -2, 0, 0, 0)),
    "mH": (1e-3, (1, 2, -2, -2, 0, 0, 0)),
    "uH": (1e-6, (1, 2, -2, -2, 0, 0, 0)),
    "μH": (1e-6, (1, 2, -2, -2, 0, 0, 0)),
    # Magnetic field B (M T^-2 I^-1) & flux Wb (M L^2 T^-2 I^-1)
    "T": (1.0, (1, 0, -2, -1, 0, 0, 0)),
    "mT": (1e-3, (1, 0, -2, -1, 0, 0, 0)),
    "uT": (1e-6, (1, 0, -2, -1, 0, 0, 0)),
    "μT": (1e-6, (1, 0, -2, -1, 0, 0, 0)),
    "G": (1e-4, (1, 0, -2, -1, 0, 0, 0)),
    "Gauss": (1e-4, (1, 0, -2, -1, 0, 0, 0)),
    "Wb": (1.0, (1, 2, -2, -1, 0, 0, 0)),
    # Amount & luminous intensity
    "mol": (1.0, (0, 0, 0, 0, 0, 1, 0)),
    "cd": (1.0, (0, 0, 0, 0, 0, 0, 1)),
}


def _dim_add(a: Dim, b: Dim, sign: int = 1) -> Dim:
    return tuple(a[i] + sign * b[i] for i in range(7))  # type: ignore[return-value]


def _dim_mul(a: Dim, p: int) -> Dim:
    return tuple(a[i] * p for i in range(7))  # type: ignore[return-value]


def normalize_unit_latex(raw: str | None) -> str:
    """Clean LaTeX wrappers around a unit string without altering unit symbols."""
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s or s.lower() in ("none", "nan", "null", "n/a", "dimensionless", "times"):
        return ""
    s = s.strip("$").strip()
    # Unwrap \mathrm{...}, \text{...}, \operatorname{...}, \rm{...}, \unit{...}
    for _ in range(4):
        s_new = re.sub(r"\\(?:mathrm|text|textrm|operatorname|unit|si|rm)\s*\{([^{}]*)\}", r"\1", s)
        if s_new == s:
            break
        s = s_new
    s = s.replace("\\,", " ").replace("\\;", " ").replace("\\:", " ").replace("\\!", "")
    s = s.replace("~", " ").replace("\\ ", " ")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\Omega", "Ω").replace("\\mu", "μ").replace("\\AA", "Å")
    s = s.replace("\\%", "%")
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}", "°", s)
    s = re.sub(r"\^\s*\\circ", "°", s)
    s = s.replace("\\circ", "°")
    s = s.replace("\\left", "").replace("\\right", "")
    # Convert balanced \frac{A}{B} / \dfrac{A}{B} to (A)/(B), allowing nested braces like m^{3}
    def _replace_frac_once(text: str) -> str:
        m = re.search(r"\\d?frac\s*\{", text)
        if not m:
            return text
        def _read_group(src: str, open_idx: int) -> tuple[str, int] | None:
            if open_idx >= len(src) or src[open_idx] != "{":
                return None
            depth = 0
            for k in range(open_idx, len(src)):
                if src[k] == "{":
                    depth += 1
                elif src[k] == "}":
                    depth -= 1
                    if depth == 0:
                        return src[open_idx + 1 : k], k + 1
            return None
        g1 = _read_group(text, m.end() - 1)
        if g1 is None:
            return text
        num, nxt = g1
        while nxt < len(text) and text[nxt].isspace():
            nxt += 1
        g2 = _read_group(text, nxt)
        if g2 is None:
            return text
        den, end_idx = g2
        return text[: m.start()] + f"({num})/({den})" + text[end_idx:]

    for _ in range(6):
        s_new = _replace_frac_once(s)
        if s_new == s:
            break
        s = s_new
    s = re.sub(r"\s+", " ", s).strip()
    if s.lower() in ("none", ""):
        return ""
    return s


def is_celsius_unit(unit_str: str) -> bool:
    u = normalize_unit_latex(unit_str).replace(" ", "")
    return u in ("°C", "degC", "C°")


def parse_unit_expression(raw_unit: str | None) -> tuple[float, Dim] | None:
    """Parse a compound physics unit expression into (scale_to_SI, dims).

    Returns None if empty or unrecognized. Handles products, quotients,
    parentheses, and integer exponents (e.g., ``m/s^2``, ``kg*m^-3``, ``(kg)/(m^3)``,
    ``J/(mol*K)``, ``cm s^{-2}``).
    """
    u = normalize_unit_latex(raw_unit)
    if not u:
        return None
    if is_celsius_unit(u):
        # Celsius handled specially by caller for affine +273.15 conversion
        return None

    # Tokenize into symbols, /, *, (, ), ^int
    s = u.replace("{", "").replace("}", "")
    # Insert '*' between adjacent unit tokens separated by spaces (not around / or *)
    tokens: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "/*()^":
            tokens.append(ch)
            i += 1
            continue
        if ch in "+-" and tokens and tokens[-1] == "^":
            # Signed exponent
            j = i + 1
            while j < n and s[j].isdigit():
                j += 1
            tokens.append(s[i:j])
            i = j
            continue
        if ch.isdigit():
            j = i
            while j < n and s[j].isdigit():
                j += 1
            tokens.append(s[i:j])
            i = j
            continue
        if ch in "%°ÅΩμ" or ch.isalpha():
            j = i + 1
            while j < n and (s[j].isalpha() or s[j] in "-°ÅΩμ"):
                if s[j] == "-" and (j + 1 >= n or not s[j + 1].isalpha()):
                    break
                j += 1
            tokens.append(s[i:j])
            i = j
            continue
        return None

    if not tokens:
        return None

    # Recursive descent parser: expr := term (('*' | '/' | implicit '*') term)*
    pos = 0

    def parse_atom() -> tuple[float, Dim] | None:
        nonlocal pos
        if pos >= len(tokens):
            return None
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            val = parse_expr()
            if val is None or pos >= len(tokens) or tokens[pos] != ")":
                return None
            pos += 1
        elif tok in _UNIT_TABLE:
            pos += 1
            val = _UNIT_TABLE[tok]
        else:
            return None
        # Optional exponent ^k
        if pos < len(tokens) and tokens[pos] == "^":
            pos += 1
            if pos >= len(tokens):
                return None
            try:
                exp = int(tokens[pos])
            except ValueError:
                return None
            pos += 1
            val = (val[0] ** exp, _dim_mul(val[1], exp))
        return val

    def parse_expr() -> tuple[float, Dim] | None:
        nonlocal pos
        lhs = parse_atom()
        if lhs is None:
            return None
        scale, dims = lhs
        while pos < len(tokens) and tokens[pos] != ")":
            op = "*"
            if tokens[pos] in ("*", "/"):
                op = tokens[pos]
                pos += 1
            rhs = parse_atom()
            if rhs is None:
                return None
            if op == "*":
                scale *= rhs[0]
                dims = _dim_add(dims, rhs[1], +1)
            else:
                scale /= rhs[0]
                dims = _dim_add(dims, rhs[1], -1)
        return (scale, dims)

    out = parse_expr()
    if out is None or pos != len(tokens):
        return None
    return out


_SCI_NUM_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?:\s*(?:\\times|\\cdot|\*|x)\s*10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?)?"
)


def _try_parse_pure_float(expr: str) -> float | None:
    """Parse a clean numeric/LaTeX scalar (including fractions, scientific notation, pi)."""
    s = expr.strip().strip("$").strip()
    s = s.replace("\\left", "").replace("\\right", "").replace(",", "")
    if not s:
        return None
    # Direct scientific LaTeX like 1.602 \times 10^{-19}
    m = re.fullmatch(
        r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
        r"(?:\s*(?:\\times|\\cdot|\*)\s*10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?)?",
        s,
    )
    if m:
        val = float(m.group(1))
        if m.group(2) is not None:
            val *= 10.0 ** int(m.group(2))
        return val
    # Try simple numeric SymPy evaluation (only if no free physics variables!)
    try:
        import sympy as sp

        cleaned = s
        for _ in range(4):
            fm = re.search(r"\\(?:d?frac)\s*\{([^{}]*)\}\s*\{([^{}]*)\}", cleaned)
            if not fm:
                break
            cleaned = cleaned[: fm.start()] + f"(({fm.group(1)})/({fm.group(2)}))" + cleaned[fm.end() :]
        cleaned = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", cleaned)
        cleaned = cleaned.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
        cleaned = cleaned.replace("^", "**").replace("{", "(").replace("}", ")")
        # Reject if letters other than pi/sqrt/e/E appear
        letters = re.findall(r"[A-Za-z]+", cleaned)
        allowed = {"pi", "sqrt", "e", "E"}
        if any(tok not in allowed for tok in letters):
            return None
        val_sym = sp.sympify(cleaned, locals={"pi": sp.pi, "sqrt": sp.sqrt, "e": sp.E})
        if val_sym.free_symbols:
            return None
        fval = float(val_sym.evalf())
        if math.isfinite(fval):
            return fval
    except Exception:
        return None
    return None


def split_quantity_and_unit(raw_expr: str) -> tuple[float | None, str, str]:
    """Split a boxed physics expression into (numeric_value_or_None, unit_str, cleaned_expr).

    Examples:
      '9.8 \\mathrm{m/s^2}' -> (9.8, 'm/s^2', '9.8')
      '980 \\text{cm}\\cdot\\text{s}^{-2}' -> (980.0, 'cm*s^-2', '980')
      '1.602 \\times 10^{-19} \\mathrm{J}' -> (1.602e-19, 'J', '1.602 \\times 10^{-19}')
      '\\frac{1}{2} m v^2' -> (None, '', '\\frac{1}{2} m v^2')
    """
    s = str(raw_expr).strip().strip("$").strip()
    # Strip trailing punctuation like '.' or ','
    s = re.sub(r"[.,;]+$", "", s).strip()
    # Strip leading variable assignment like "v = 10 m/s" or "a = 9.8 m/s^2"
    eq_m = re.match(r"^[A-Za-z\\][A-Za-z0-9_{}\\^']{0,16}\s*=\s*(.+)$", s)
    if eq_m:
        s = eq_m.group(1).strip()

    # Case 1: Pure number (no trailing unit)
    pure = _try_parse_pure_float(s)
    if pure is not None:
        return (pure, "", s)

    # Case 2: Leading scientific/decimal number followed by unit expression
    m = _SCI_NUM_RE.match(s)
    if m:
        num_str = m.group(0).strip()
        rest = s[m.end() :].strip()
        # Strip leading spacing macros like \, or ~
        rest_clean = re.sub(r"^(?:\\[,;:! ]|~|\s)+", "", rest).strip()
        if rest_clean:
            # Check if rest_clean is Celsius or a valid compound unit
            if is_celsius_unit(rest_clean) or parse_unit_expression(rest_clean) is not None:
                val = float(m.group(1))
                if m.group(2) is not None:
                    val *= 10.0 ** int(m.group(2))
                return (val, normalize_unit_latex(rest_clean), num_str)

    # Case 3: Pure fraction/pi expression followed by \mathrm{unit} or \text{unit} or ^\circ
    m_tail = re.match(
        r"^(.+?)\s*(?:\\[,;:! ]|~|\s)*(\\(?:mathrm|text|textrm|unit)\s*\{[^{}]+\}.*|\^\s*\{?\s*\\circ\s*\}?|\\%|%)$",
        s,
    )
    if m_tail:
        val = _try_parse_pure_float(m_tail.group(1))
        unit_part = m_tail.group(2).strip()
        if val is not None and (is_celsius_unit(unit_part) or parse_unit_expression(unit_part) is not None):
            return (val, normalize_unit_latex(unit_part), m_tail.group(1).strip())

    # Case 4: Trailing bare angle/percent or simple unit after pure numeric expression
    m_bare = re.match(r"^(.+?)\s+([A-Za-z°%Ωμ][A-Za-z0-9/*^_{}\\.\-°%Ωμ\s]*)$", s)
    if m_bare:
        val = _try_parse_pure_float(m_bare.group(1))
        unit_part = m_bare.group(2).strip()
        if val is not None and (is_celsius_unit(unit_part) or parse_unit_expression(unit_part) is not None):
            return (val, normalize_unit_latex(unit_part), m_bare.group(1).strip())

    return (None, "", s)


def _split_top_level_tuple(expr: str) -> list[str]:
    """Split a top-level comma/semicolon-separated tuple '(a, b)' or 'a, b'."""
    s = expr.strip().strip("$").strip()
    if (s.startswith("(") and s.endswith(")")) or (s.startswith("\\left(") and s.endswith("\\right)")):
        inner = s[6:-7].strip() if s.startswith("\\left(") else s[1:-1].strip()
        # Only unwrap if parens match at outer boundary
        depth = 0
        balanced = True
        for ch in inner:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
                if depth < 0:
                    balanced = False
                    break
        if balanced and depth == 0:
            s = inner

    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch in ",;" and depth == 0:
            part = "".join(cur).strip()
            if part:
                parts.append(part)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts if parts else [s]


def _canonical_physics_latex(s: str) -> str:
    """Normalize physics LaTeX formatting (spacing, roman constants, subscripts) without changing math."""
    out = s.strip().strip("$").strip()
    out = out.replace("\\left", "").replace("\\right", "")
    out = out.replace("\\,", " ").replace("\\;", " ").replace("\\:", " ").replace("\\!", "")
    out = out.replace("~", " ").replace("\\ ", " ")
    # Normalize \mathrm{e}, \mathrm{i}, \mathrm{B}, \text{out}, etc.
    out = re.sub(r"\\(?:mathrm|text|textrm|rm|boldsymbol|mathbf)\s*\{\s*([A-Za-z0-9_]+)\s*\}", r"\1", out)
    out = re.sub(r"\\operatorname\s*\{\s*([A-Za-z]+)\s*\}", r"\\\1", out)
    out = out.replace("\\cdot", " ").replace("\\times", "*")
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _verify_symbolic_pair(gold_expr: str, pred_expr: str, timeout_seconds: int = 8) -> tuple[bool, str]:
    """Verify two symbolic physics expressions via canonical match + math_verify + SymPy fallback."""
    from math_verify import LatexExtractionConfig, parse, verify

    g_raw = gold_expr.strip().strip("$").strip()
    p_raw = pred_expr.strip().strip("$").strip()
    # Strip leading LHS assignment when comparing RHS (e.g., "U_E = \frac{1}{3}\alpha E_0" vs "\frac{1}{3}\alpha E_0")
    for sep in ("=", "\\approx"):
        if sep not in g_raw and sep in p_raw:
            p_raw = p_raw.split(sep)[-1].strip()
        if sep not in p_raw and sep in g_raw:
            g_raw = g_raw.split(sep)[-1].strip()

    g = _canonical_physics_latex(g_raw)
    p = _canonical_physics_latex(p_raw)

    # Fast exact canonical match (handles ket notation, \odot, differential operators, etc.)
    if g.replace(" ", "") == p.replace(" ", "") and g:
        return True, "symbolic_canonical_exact"

    # Also compare RHS if both contain '=' or '\approx'
    for sep in ("=", "\\approx"):
        if sep in g and sep in p:
            gr = g.split(sep)[-1].strip()
            pr = p.split(sep)[-1].strip()
            if gr.replace(" ", "") == pr.replace(" ", "") and gr:
                return True, "symbolic_canonical_rhs"
            g, p = gr, pr

    try:
        with _alarm_timeout(timeout_seconds):
            extract = [LatexExtractionConfig()]
            tg = parse(f"${g}$", extract, fallback_mode="no_fallback")
            tp = parse(f"${p}$", extract, fallback_mode="no_fallback")
            if tg and tp and bool(verify(tg, tp)):
                return True, "symbolic_math_verify"
    except _VerifierTimeout:
        return False, "timeout"
    except Exception:
        pass

    # Fallback: SymPy difference simplification for simple expressions
    try:
        import sympy as sp

        def _to_sym(x: str):
            y = x
            for _ in range(4):
                fm = re.search(r"\\(?:d?frac)\s*\{([^{}]*)\}\s*\{([^{}]*)\}", y)
                if not fm:
                    break
                y = y[: fm.start()] + f"(({fm.group(1)})/({fm.group(2)}))" + y[fm.end() :]
            y = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", y)
            y = re.sub(r"\\(?:mathrm|text|rm)\s*\{([^{}]*)\}", r"\1", y)
            y = y.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
            y = y.replace("^", "**").replace("{", "(").replace("}", ")")
            # Insert implicit multiplication: 2gh -> 2*g*h, 0.5 m v**2 -> 0.5*m*v**2
            y = re.sub(r"(\d)\s*([A-Za-z(])", r"\1*\2", y)
            y = re.sub(r"\)\s*([A-Za-z0-9(])", r")*\1", y)
            y = re.sub(r"\b([A-Za-z])\s+([A-Za-z])", r"\1*\2", y)
            return sp.sympify(y)

        with _alarm_timeout(timeout_seconds):
            sg, sp_val = _to_sym(g), _to_sym(p)
            diff = sp.simplify(sg - sp_val)
            if diff == 0:
                return True, "symbolic_sympy"
            # Check positive-real assumption for sqrt(a^2) == a in physics
            if sp.simplify(sg.expand() - sp_val.expand()) == 0:
                return True, "symbolic_sympy_expand"
    except _VerifierTimeout:
        return False, "timeout"
    except Exception:
        pass

    return False, "symbolic_mismatch"


def _numeric_close(
    gold_val: float,
    pred_val: float,
    *,
    abs_error: float | None = None,
    rel_tol: float = 1e-2,
    zero_abs_tol: float = 1e-12,
) -> bool:
    """Scale-invariant numerical comparison for physics quantities (physics_grader_v1.1).

    - Never applies a fixed SI absolute tolerance floor to non-zero quantities.
    - When explicit ``abs_error`` (in the comparison unit) is provided, checks
      ``|gold - pred| <= abs_error`` (with only a 1e-9 relative IEEE-754 guard).
    - Otherwise, for ``gold_val != 0``, checks pure relative tolerance
      ``|gold - pred| <= rel_tol * |gold_val|``.
    - Only when ``gold_val == 0`` applies ``|pred_val| <= zero_abs_tol``.
    """
    if not (math.isfinite(gold_val) and math.isfinite(pred_val)):
        return False
    diff = abs(gold_val - pred_val)
    if abs_error is not None:
        if not (math.isfinite(abs_error) and abs_error >= 0.0):
            return False
        eps = 1e-9 * abs_error + 1e-15 * max(abs(gold_val), abs(pred_val))
        return diff <= abs_error + eps
    if gold_val == 0.0:
        return diff <= zero_abs_tol
    tol = rel_tol * abs(gold_val)
    return diff <= tol * (1.0 + 1e-9)


def _grade_single_quantity(
    gold_expr: str,
    pred_expr: str,
    gold_unit_meta: str | None = None,
    abs_error_meta: float | None = None,
    rel_tol: float = 1e-2,
    zero_abs_tol: float = 1e-12,
    timeout_seconds: int = 8,
) -> dict[str, Any]:
    """Grade one scalar/symbolic physics quantity with strict dimensional enforcement."""
    g_val, g_unit_inline, g_clean = split_quantity_and_unit(gold_expr)
    p_val, p_unit_inline, p_clean = split_quantity_and_unit(pred_expr)

    g_unit = g_unit_inline or normalize_unit_latex(gold_unit_meta)
    p_unit = p_unit_inline

    # Numeric path when both values parse numerically
    if g_val is not None and p_val is not None:
        g_is_c = is_celsius_unit(g_unit)
        p_is_c = is_celsius_unit(p_unit)
        g_parsed = parse_unit_expression(g_unit) if g_unit and not g_is_c else None
        p_parsed = parse_unit_expression(p_unit) if p_unit and not p_is_c else None

        # Celsius <-> Kelvin special affine handling
        if g_is_c or p_is_c:
            g_si = (g_val + 273.15) if g_is_c else (g_val * g_parsed[0] if g_parsed else None)
            p_si = (p_val + 273.15) if p_is_c else (p_val * p_parsed[0] if p_parsed else None)
            if g_is_c and not p_unit:
                # Prediction omitted °C; compare directly in °C
                ok = _numeric_close(
                    g_val, p_val, abs_error=abs_error_meta, rel_tol=rel_tol, zero_abs_tol=zero_abs_tol
                )
                return {
                    "correct": ok,
                    "status": "graded_numeric_unit_omitted",
                    "pred_unit_omitted": True,
                    "gold_unit": g_unit,
                    "pred_unit": p_unit,
                }
            if g_is_c and p_is_c:
                ok = _numeric_close(
                    g_val, p_val, abs_error=abs_error_meta, rel_tol=rel_tol, zero_abs_tol=zero_abs_tol
                )
                return {
                    "correct": ok,
                    "status": "graded_numeric_si_temp",
                    "pred_unit_omitted": False,
                    "gold_unit": g_unit,
                    "pred_unit": p_unit,
                }
            g_dim = (0, 0, 0, 0, 1, 0, 0) if g_is_c else (g_parsed[1] if g_parsed else None)
            p_dim = (0, 0, 0, 0, 1, 0, 0) if p_is_c else (p_parsed[1] if p_parsed else None)
            if g_dim != p_dim or g_si is None or p_si is None:
                return {"correct": False, "status": "wrong_dimensions", "gold_unit": g_unit, "pred_unit": p_unit}
            err_k = (
                abs_error_meta
                if (abs_error_meta is not None and g_is_c)
                else (abs_error_meta * g_parsed[0] if (abs_error_meta is not None and g_parsed is not None) else None)
            )
            ok = _numeric_close(g_si, p_si, abs_error=err_k, rel_tol=rel_tol, zero_abs_tol=zero_abs_tol)
            return {"correct": ok, "status": "graded_numeric_si_temp", "gold_unit": g_unit, "pred_unit": p_unit}

        # Case A: Both carry recognized units -> enforce exact dimensions & compare in gold's unit
        if g_parsed is not None and p_parsed is not None:
            g_scale, g_dim = g_parsed
            p_scale, p_dim = p_parsed
            if g_dim != p_dim:
                return {
                    "correct": False,
                    "status": "wrong_dimensions",
                    "gold_unit": g_unit,
                    "pred_unit": p_unit,
                }
            # Convert prediction into gold's stated unit so zero_abs_tol and abs_error_meta stay scale-exact
            p_in_gold = p_val * (p_scale / g_scale)
            ok = _numeric_close(
                g_val,
                p_in_gold,
                abs_error=abs_error_meta,
                rel_tol=rel_tol,
                zero_abs_tol=zero_abs_tol,
            )
            return {
                "correct": ok,
                "status": "graded_numeric_si",
                "pred_unit_omitted": False,
                "gold_unit": g_unit,
                "pred_unit": p_unit,
            }

        # Case B: Gold is dimensionless, prediction attached a non-dimensionless unit -> REJECT
        if not g_unit and p_parsed is not None and p_parsed[1] != DIM_ZERO:
            return {
                "correct": False,
                "status": "wrong_dimensions",
                "gold_unit": "",
                "pred_unit": p_unit,
            }

        # Case C: Gold has unit, prediction omitted unit -> compare numerically in gold's stated unit
        if g_unit and not p_unit:
            ok = _numeric_close(
                g_val, p_val, abs_error=abs_error_meta, rel_tol=rel_tol, zero_abs_tol=zero_abs_tol
            )
            return {
                "correct": ok,
                "status": "graded_numeric_unit_omitted",
                "pred_unit_omitted": True,
                "gold_unit": g_unit,
                "pred_unit": "",
            }

        # Case D: Both dimensionless (or dimensionless unit like %, rad/deg vs scalar)
        if not g_unit and not p_unit:
            ok = _numeric_close(
                g_val, p_val, abs_error=abs_error_meta, rel_tol=rel_tol, zero_abs_tol=zero_abs_tol
            )
            return {
                "correct": ok,
                "status": "graded_numeric_dimensionless",
                "pred_unit_omitted": False,
                "gold_unit": "",
                "pred_unit": "",
            }

        # Case E: Gold is dimensionless scalar, prediction is dimensionless unit (e.g., 50% vs 0.5)
        if not g_unit and p_parsed is not None and p_parsed[1] == DIM_ZERO:
            p_si = p_val * p_parsed[0]
            ok = _numeric_close(
                g_val, p_si, abs_error=abs_error_meta, rel_tol=rel_tol, zero_abs_tol=zero_abs_tol
            )
            return {"correct": ok, "status": "graded_numeric_dimless_unit", "gold_unit": "", "pred_unit": p_unit}

    # Symbolic path (expressions like \frac{1}{2} m v^2)
    ok_sym, sym_status = _verify_symbolic_pair(g_clean, p_clean, timeout_seconds=timeout_seconds)
    return {
        "correct": ok_sym,
        "status": sym_status,
        "pred_unit_omitted": False,
        "gold_unit": g_unit,
        "pred_unit": p_unit,
    }


def verify_physics_response(
    gold: str,
    response_text: str,
    truncated: bool,
    gold_unit: str | None = None,
    abs_error: float | None = None,
    rel_tol: float = 1e-2,
    timeout_seconds: int = 8,
) -> dict[str, Any]:
    """Verify a physics response with dimensional, unit, tolerance, multi-quantity & symbolic checks."""
    diag = extract_answer_diagnostics(response_text)
    boxed = diag["extracted_answer"]
    base: dict[str, Any] = {
        "correct": False,
        "reward": 0.0,
        "extracted_answer": boxed,
        "has_boxed_answer": diag["has_boxed_answer"],
        "box_location": diag["box_location"],
        "has_unclosed_boxed": diag["has_unclosed_boxed"],
        "parser_status": "",
        "failure_category": "",
        "pred_unit_omitted": False,
        "grader_version": PHYSICS_GRADER_VERSION,
    }

    if truncated:
        base["parser_status"] = "truncated_with_box" if boxed is not None else "truncated_no_box"
        base["failure_category"] = "truncation"
        return base

    if boxed is None or not str(boxed).strip():
        base["parser_status"] = "unboxed_malformed_box" if diag["has_unclosed_boxed"] else "unboxed"
        base["failure_category"] = "extraction_malformed" if diag["has_unclosed_boxed"] else "extraction_missing"
        return base

    # Clean gold \boxed{...} wrapper if present (UGPhysics stores "\boxed{...}")
    clean_gold = str(gold).strip()
    if "\\boxed" in clean_gold:
        g_diag = extract_answer_diagnostics(clean_gold)
        if g_diag["extracted_answer"]:
            clean_gold = g_diag["extracted_answer"].strip()
    clean_gold = clean_gold.strip("$").strip()
    clean_pred = str(boxed).strip().strip("$").strip()

    if not clean_gold:
        base["parser_status"] = "empty_gold"
        base["failure_category"] = "parser_failure_target"
        return base

    # Multi-quantity tuple check
    gold_parts = _split_top_level_tuple(clean_gold)
    pred_parts = _split_top_level_tuple(clean_pred)
    if len(gold_parts) > 1 or len(pred_parts) > 1:
        if len(gold_parts) != len(pred_parts):
            base["parser_status"] = "multi_quantity_arity_mismatch"
            base["failure_category"] = "physics_incorrect"
            return base
        unit_parts = [u.strip() for u in str(gold_unit or "").split(",")] if gold_unit else []
        all_ok = True
        statuses = []
        omitted_any = False
        for idx, (gp, pp) in enumerate(zip(gold_parts, pred_parts, strict=True)):
            u_i = unit_parts[idx] if idx < len(unit_parts) else (gold_unit if len(unit_parts) <= 1 else None)
            res = _grade_single_quantity(
                gp, pp, gold_unit_meta=u_i, abs_error_meta=abs_error, rel_tol=rel_tol, timeout_seconds=timeout_seconds
            )
            statuses.append(res["status"])
            omitted_any = omitted_any or bool(res.get("pred_unit_omitted", False))
            if not res["correct"]:
                all_ok = False
        base["correct"] = all_ok
        base["reward"] = 1.0 if all_ok else 0.0
        base["parser_status"] = "multi_quantity_ok" if all_ok else f"multi_quantity_fail:{','.join(statuses)}"
        base["failure_category"] = "correct" if all_ok else (
            "wrong_dimensions" if "wrong_dimensions" in statuses else "physics_incorrect"
        )
        base["pred_unit_omitted"] = omitted_any
        return base

    res = _grade_single_quantity(
        clean_gold,
        clean_pred,
        gold_unit_meta=gold_unit,
        abs_error_meta=abs_error,
        rel_tol=rel_tol,
        timeout_seconds=timeout_seconds,
    )
    ok = bool(res["correct"])
    base["correct"] = ok
    base["reward"] = 1.0 if ok else 0.0
    base["parser_status"] = str(res["status"])
    base["pred_unit_omitted"] = bool(res.get("pred_unit_omitted", False))
    if ok:
        base["failure_category"] = "correct"
    elif res["status"] == "wrong_dimensions":
        base["failure_category"] = "wrong_dimensions"
    elif res["status"] == "timeout":
        base["failure_category"] = "infrastructure_timeout"
    else:
        base["failure_category"] = "physics_incorrect"
    return base


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_frozen_physics_manifest(
    output_dir: Path,
    seed: int = 20261219,
    ug_per_topic: int = 8,
) -> dict[str, Any]:
    """Build and freeze the 160-problem untouched OOD Physics manifest (104 UGPhysics + 56 OlympiadBench)."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    ug_counts: dict[str, dict[str, int]] = {}

    # 1. UGPhysics: 13 topics x 8 items = 104
    for topic in UGPHYSICS_TOPICS:
        fp = hf_hub_download("UGPhysics/ugphysics", f"{topic}/en.jsonl", repo_type="dataset")
        rows = [json.loads(line) for line in open(fp, encoding="utf-8")]
        nv_pool: list[dict] = []
        ex_pool: list[dict] = []
        for r in rows:
            if str(r.get("is_multiple_answer", "")).lower() == "true":
                continue
            at = str(r.get("answer_type", "")).strip()
            if at not in ("NV", "EX"):
                continue
            prob = str(r.get("problem", "")).strip()
            ans = str(r.get("answers", "")).strip()
            if not prob or not ans or _FIG_DEP_RE.search(prob):
                continue
            # Require extractable gold answer
            g_diag = extract_answer_diagnostics(ans) if "\\boxed" in ans else {"extracted_answer": ans}
            clean_ans = str(g_diag["extracted_answer"] or "").strip()
            if not clean_ans:
                continue
            (nv_pool if at == "NV" else ex_pool).append(r)

        nv_pool.sort(key=lambda x: str(x.get("index", "")))
        ex_pool.sort(key=lambda x: str(x.get("index", "")))
        rng.shuffle(nv_pool)
        rng.shuffle(ex_pool)

        n_ex = min(ug_per_topic // 2, len(ex_pool))
        n_nv = min(ug_per_topic - n_ex, len(nv_pool))
        # Fill any shortfall from remaining ex_pool
        if n_nv + n_ex < ug_per_topic:
            n_ex = min(len(ex_pool), ug_per_topic - n_nv)
        chosen = nv_pool[:n_nv] + ex_pool[:n_ex]
        assert len(chosen) == ug_per_topic, f"{topic}: got {len(chosen)} != {ug_per_topic}"
        ug_counts[topic] = {"NV": n_nv, "EX": n_ex, "total": len(chosen)}

        for r in chosen:
            unit_raw = str(r.get("unit", "")).strip()
            unit_clean = normalize_unit_latex(unit_raw)
            prompt_text = str(r["problem"]).strip()
            if unit_clean and unit_clean.lower() not in prompt_text.lower():
                prompt_text = f"{prompt_text}\n\nProvide your final answer (unit: {unit_clean}) inside \\boxed{{}}."
            items.append(
                {
                    "canon_id": f"ugphysics::{topic}::{r['index']}",
                    "benchmark": "ugphysics",
                    "domain_key": "physics_ood",
                    "stratum": f"ugphysics::{topic}",
                    "topic": topic,
                    "answer_type": str(r["answer_type"]).strip(),
                    "problem": str(r["problem"]).strip(),
                    "prompt_text": prompt_text,
                    "gold_answer": str(r["answers"]).strip(),
                    "gold_unit": unit_clean,
                    "abs_error": None,
                    "rel_tol": 1e-2,
                    "answer_format": "boxed",
                    "level": str(r.get("level", "")),
                    "source_id": str(r["index"]),
                }
            )

    # 2. OlympiadBench OE_TO_physics_en_COMP: 56 text-only problems across 5 subfields
    fp_ob = hf_hub_download(
        "Hothan/OlympiadBench",
        "OlympiadBench/OE_TO_physics_en_COMP/OE_TO_physics_en_COMP.parquet",
        repo_type="dataset",
    )
    df = pd.read_parquet(fp_ob)
    ob_counts: dict[str, dict[str, int]] = {}
    for sf, (q_num, q_expr) in OLYMPIAD_SUBFIELD_QUOTAS.items():
        sub_df = df[df["subfield"] == sf]
        num_pool: list[dict] = []
        expr_pool: list[dict] = []
        for _, row in sub_df.iterrows():
            if bool(row["is_multiple_answer"]) or str(row["modality"]) != "Text-only":
                continue
            at = str(row["answer_type"]).strip()
            if at not in ("Numerical", "Expression"):
                continue
            q = str(row["question"]).strip()
            fa = row["final_answer"]
            if not q or _FIG_DEP_RE.search(q) or fa is None or len(fa) == 0:
                continue
            gold_s = str(fa[0]).strip()
            if not gold_s:
                continue
            rec = row.to_dict()
            rec["_gold_s"] = gold_s
            (num_pool if at == "Numerical" else expr_pool).append(rec)

        num_pool.sort(key=lambda x: str(x["id"]))
        expr_pool.sort(key=lambda x: str(x["id"]))
        rng.shuffle(num_pool)
        rng.shuffle(expr_pool)

        chosen_ob = num_pool[:q_num] + expr_pool[:q_expr]
        assert len(chosen_ob) == q_num + q_expr, f"OlympiadBench {sf}: got {len(chosen_ob)}"
        ob_counts[sf] = {"Numerical": q_num, "Expression": q_expr, "total": len(chosen_ob)}

        for r in chosen_ob:
            ctx = str(r.get("context") or "").strip()
            q_body = str(r["question"]).strip()
            prompt_text = f"{ctx}\n\n{q_body}" if ctx and ctx.lower() != "none" else q_body
            unit_clean = normalize_unit_latex(r.get("unit"))
            if unit_clean:
                prompt_text = f"{prompt_text}\n\nProvide your final answer (unit: {unit_clean}) inside \\boxed{{}}."
            err_val: float | None = None
            raw_err = r.get("error")
            if raw_err is not None and str(raw_err).strip().lower() not in ("", "none", "nan"):
                try:
                    fe = float(str(raw_err).strip())
                    if math.isfinite(fe) and fe > 0:
                        err_val = fe
                except ValueError:
                    err_val = None
            items.append(
                {
                    "canon_id": f"olympiadbench::{sf.lower().replace(' ', '_')}::{r['id']}",
                    "benchmark": "olympiadbench_physics",
                    "domain_key": "physics_ood",
                    "stratum": f"olympiadbench::{sf}",
                    "topic": sf,
                    "answer_type": str(r["answer_type"]).strip(),
                    "problem": q_body,
                    "prompt_text": prompt_text,
                    "gold_answer": r["_gold_s"],
                    "gold_unit": unit_clean,
                    "abs_error": err_val,
                    "rel_tol": 1e-2,
                    "answer_format": "boxed",
                    "level": str(r.get("difficulty", "Competition")),
                    "source_id": str(r["id"]),
                }
            )

    manifest_path = output_dir / "physics_ood_160.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    audit = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "grader_version": PHYSICS_GRADER_VERSION,
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "total_problems": len(items),
        "ugphysics_total": sum(v["total"] for v in ug_counts.values()),
        "olympiadbench_total": sum(v["total"] for v in ob_counts.values()),
        "ugphysics_by_topic": ug_counts,
        "olympiadbench_by_subfield": ob_counts,
        "n_with_unit": sum(1 for it in items if it["gold_unit"]),
        "n_with_explicit_abs_error": sum(1 for it in items if it["abs_error"] is not None),
        "default_rel_tol": 1e-2,
        "eligibility_rules": {
            "language": "English",
            "modality": "Text-only (zero figure/diagram references)",
            "single_answer_only": True,
            "allowed_answer_types": {"ugphysics": ["NV", "EX"], "olympiadbench": ["Numerical", "Expression"]},
        },
        "weighting_protocol": {
            "benchmark_level": "Report UGPhysics (104) and OlympiadBench (56) separately plus unweighted pooled (160) and equal-benchmark 50/50 macro average.",
            "topic_level": "Equal 8 items/topic across all 13 UGPhysics topics; OlympiadBench balanced across 5 competition subfields.",
        },
    }
    audit_path = output_dir / "physics_manifest_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit
