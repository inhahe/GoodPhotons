"""FTSL's functions of numbers, defined once for loom: each with a scalar form and a numpy form.

ftrace evaluates a pattern or field expression in ``src/pattern.h`` (``evalPattern``), where several functions
guard an edge the C library would not: ``sqrt`` of a negative is 0, ``log`` of 0 is ``log(1e-300)``,
``smoothstep`` with equal edges is 0, ``x / 0`` and ``x % 0`` are 0, and ``min``, ``max``, ``clamp`` and
``saturate`` are C's ``fmin``/``fmax``, which pass over a NaN argument. loom evaluates the same expressions in
two places:

- :mod:`loom.textvalue` reads FTSL text (``expr``, ``arr``, ``Grid("...")``) and folds or animates it one
  number at a time: the **scalar** forms;
- :mod:`loom.spatial` evaluates a field over numpy arrays (``SpatialExpr.eval_np``) for previews, isosurfaces
  and bakes, and emits the same field as FTSL for ftrace: the **array** forms.

Both forms of a function sit side by side here, each written from the C code above it, so a formula gives the
same value through a text value, a spatial field and ftrace's render. They are total: a scalar form returns
C's answer (an infinity, a NaN) where Python's ``math`` would raise, and an array form computes with numpy's
floating-point warnings off, since C's IEEE results are the definition rather than an accident to warn about.
``tests/test_ftslmath.py`` holds each array form to its scalar one over every combination of edge values.

``OPERATORS`` holds FTSL's ``/``, ``%`` and ``^`` (``^`` is ``pow``); ``+ - *`` need no table.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, NamedTuple

try:  # numpy is needed only by the array forms (a field's numeric evaluation), as in loom.spatial
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


class FtslFunction(NamedTuple):
    """One of FTSL's functions of numbers. ``arity``: how many arguments FTSL's call takes. ``scalar``: the
    function of Python floats, returning a float. ``array``: the same function of numpy arrays or floats,
    elementwise and broadcasting, returning an array or numpy scalar."""
    arity: int
    scalar: Callable[..., float]
    array: Callable[..., "_np.ndarray"]


# ---- scalar forms: C's results, where Python's math would raise --------------------------------------------

def _fmin(a: float, b: float) -> float:
    """C's ``fmin``: the other argument when one is NaN."""
    if a != a:
        return b
    if b != b:
        return a
    return a if a < b else b


def _fmax(a: float, b: float) -> float:
    """C's ``fmax``: the other argument when one is NaN."""
    if a != a:
        return b
    if b != b:
        return a
    return a if a > b else b


def _floor(x: float) -> float:
    """C's ``floor``: inf and NaN pass through, where ``math.floor`` raises, and a zero keeps its sign, which
    ``math.floor``'s integer result drops (C's ``floor(-0.0)`` is -0.0)."""
    return float(math.floor(x)) if math.isfinite(x) and x != 0.0 else x


def _exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _trig(fn: Callable[[float], float]) -> Callable[[float], float]:
    """``fn`` (``math.sin``, ``cos``, ``tan``) with C's NaN for an infinite argument, where ``math`` raises."""
    def f(x: float) -> float:
        return fn(x) if math.isfinite(x) else math.nan
    f.__name__ = fn.__name__
    return f


def _pow(a: float, b: float) -> float:
    """C's ``pow``: ``pow(+-0, y < 0)`` is +-inf (the sign kept for an odd whole ``y``), a negative base to a
    fractional power NaN, and an overflow +-inf."""
    try:
        return math.pow(a, b)
    except (ValueError, OverflowError):
        pass
    odd = b.is_integer() and b % 2.0 == 1.0
    if a == 0.0:
        return math.copysign(math.inf, a) if odd else math.inf
    if a < 0.0 and not b.is_integer():
        return math.nan
    return -math.inf if a < 0.0 and odd else math.inf


def _smoothstep(e0: float, e1: float, x: float) -> float:
    tt = (x - e0) / (e1 - e0) if e1 != e0 else 0.0
    tt = _fmin(1.0, _fmax(0.0, tt))
    return tt * tt * (3.0 - 2.0 * tt)


def _div(a: float, b: float) -> float:
    """FTSL's ``a / b`` (pattern.h ``Div``): 0 for a zero divisor."""
    return a / b if b != 0.0 else 0.0


def _mod(a: float, b: float) -> float:
    """FTSL's ``a % b`` (pattern.h ``Mod``): floor modulo, 0 for a zero divisor. A quotient that overflows
    gives C's result (``1e308 % 1e-308`` is -inf): Python's float ``/`` overflows to inf without raising."""
    return a - b * _floor(a / b) if b != 0.0 else 0.0


# ---- array forms ---------------------------------------------------------------------------------------------

def _quiet(fn: Callable[..., "_np.ndarray"]) -> Callable[..., "_np.ndarray"]:
    """``fn`` with numpy's floating-point warnings off: an inf or NaN here is C's result, as in ftrace."""
    def f(*args):
        if _np is None:  # pragma: no cover
            raise ImportError("evaluating an FTSL function over arrays needs numpy")
        with _np.errstate(all="ignore"):
            return fn(*[_np.asarray(a, dtype=float) for a in args])
    f.__name__ = getattr(fn, "__name__", "f")
    return f


def _np_sign(x):
    return (x > 0.0).astype(float) - (x < 0.0)


def _np_smoothstep(e0, e1, x):
    same = e1 == e0
    tt = _np.where(same, 0.0, (x - e0) / _np.where(same, 1.0, e1 - e0))
    tt = _np.fmin(1.0, _np.fmax(0.0, tt))
    return tt * tt * (3.0 - 2.0 * tt)


# ``/`` and ``%`` write into one output array, 0 where the divisor is, so a large field's bake holds one array a
# node beside its operands. ``out[()]`` is a numpy scalar for 0-d operands, as a ufunc gives, else the array.

def _np_div(a, b):
    out = _np.zeros(_np.broadcast(a, b).shape)
    _np.divide(a, b, out=out, where=b != 0.0)
    return out[()]


def _np_mod(a, b):
    nonzero = b != 0.0
    out = _np.zeros(_np.broadcast(a, b).shape)
    _np.divide(a, b, out=out, where=nonzero)
    _np.floor(out, out=out)
    _np.multiply(out, b, out=out, where=nonzero)  # b * floor(a / b); +0 where b is +-0, as FTSL's 0
    _np.subtract(a, out, out=out, where=nonzero)
    return out[()]


def _np_fn(name: str) -> Callable[..., "_np.ndarray"]:
    """numpy's function ``name``, looked up when it is called, so that importing this table needs no numpy."""
    def f(*args):
        return getattr(_np, name)(*args)
    f.__name__ = name
    return f


def _fn(arity: int, scalar: Callable[..., float], array: Callable[..., "_np.ndarray"]) -> FtslFunction:
    return FtslFunction(arity, scalar, _quiet(array))


FUNCTIONS: Dict[str, FtslFunction] = {
    "abs": _fn(1, abs, _np_fn("abs")),
    "sqrt": _fn(1, lambda x: math.sqrt(_fmax(0.0, x)), lambda x: _np.sqrt(_np.fmax(0.0, x))),
    "sin": _fn(1, _trig(math.sin), _np_fn("sin")),
    "cos": _fn(1, _trig(math.cos), _np_fn("cos")),
    "tan": _fn(1, _trig(math.tan), _np_fn("tan")),
    "exp": _fn(1, _exp, _np_fn("exp")),
    "log": _fn(1, lambda x: math.log(_fmax(1e-300, x)), lambda x: _np.log(_np.fmax(1e-300, x))),
    "floor": _fn(1, _floor, _np_fn("floor")),
    "fract": _fn(1, lambda x: x - _floor(x), lambda x: x - _np.floor(x)),
    "sign": _fn(1, lambda x: float((x > 0.0) - (x < 0.0)), _np_sign),
    "saturate": _fn(1, lambda x: _fmin(1.0, _fmax(0.0, x)), lambda x: _np.fmin(1.0, _np.fmax(0.0, x))),
    "min": _fn(2, _fmin, _np_fn("fmin")),
    "max": _fn(2, _fmax, _np_fn("fmax")),
    "pow": _fn(2, _pow, _np_fn("power")),
    "atan2": _fn(2, math.atan2, _np_fn("arctan2")),
    "step": _fn(2, lambda edge, x: 1.0 if x >= edge else 0.0,
                lambda edge, x: _np.where(x >= edge, 1.0, 0.0)),
    "clamp": _fn(3, lambda x, lo, hi: _fmin(hi, _fmax(lo, x)),
                 lambda x, lo, hi: _np.fmin(hi, _np.fmax(lo, x))),
    "mix": _fn(3, lambda a, b, k: a + (b - a) * k, lambda a, b, k: a + (b - a) * k),
    "smoothstep": _fn(3, _smoothstep, _np_smoothstep),
}

OPERATORS: Dict[str, FtslFunction] = {
    "/": _fn(2, _div, _np_div),
    "%": _fn(2, _mod, _np_mod),
    "^": FUNCTIONS["pow"],
}

__all__ = ["FtslFunction", "FUNCTIONS", "OPERATORS"]
