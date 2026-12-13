"""loom.ftslmath: FTSL's functions of numbers, one table for text values and spatial fields.

Each array form (loom.spatial's fields) must give what its scalar form (loom.textvalue's entries) gives, over
every combination of edge values, and both must keep ftrace's guards (src/pattern.h evalPattern).
"""
import itertools
import math
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from loom import ftslmath
from loom.ftslmath import FUNCTIONS, OPERATORS
from loom.spatial import X, Y, Z, log, smax, smoothstep, sqrt
from loom import textvalue

EDGES = [-math.inf, -1e308, -4.0, -1.0, -0.5, -0.0, 0.0, 5e-324, 1e-300, 0.5, 1.0, 2.0, 3.0, 1e308,
         math.inf, math.nan]
# libm and numpy may round these a last bit apart; everything else must agree exactly.
TRANSCENDENTAL = {"sin", "cos", "tan", "exp", "log", "atan2", "pow", "^"}


def _same(a: float, b: float, name: str) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if a == b:                                   # a zero's sign too: 1/x, atan2 and pow read it
        return a != 0.0 or math.copysign(1.0, a) == math.copysign(1.0, b)
    return name in TRANSCENDENTAL and math.isfinite(a) and math.isclose(a, b, rel_tol=4e-16, abs_tol=0.0)


@pytest.mark.parametrize("name", sorted(FUNCTIONS) + sorted(OPERATORS))
def test_array_form_matches_scalar_form_on_every_edge(name):
    fn = FUNCTIONS.get(name) or OPERATORS[name]
    combos = list(itertools.product(EDGES, repeat=fn.arity))
    cols = [np.array([c[i] for c in combos]) for i in range(fn.arity)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")            # the array form computes C's results without warning
        got = np.broadcast_to(fn.array(*cols), (len(combos),))
    bad = [(c, fn.scalar(*c), float(g)) for c, g in zip(combos, got) if not _same(fn.scalar(*c), float(g), name)]
    assert not bad, f"{name}: {len(bad)} of {len(combos)} differ, e.g. {bad[:4]}"


def test_scalar_forms_never_raise():
    for name, fn in list(FUNCTIONS.items()) + list(OPERATORS.items()):
        for c in itertools.product(EDGES, repeat=fn.arity):
            assert isinstance(fn.scalar(*c), float), (name, c)


@pytest.mark.parametrize("name, args, want", [
    ("sqrt", (-4.0,), 0.0),                          # FTSL: sqrt(max(0, x))
    ("log", (0.0,), math.log(1e-300)),               # FTSL: log(max(1e-300, x))
    ("log", (-1.0,), math.log(1e-300)),
    ("smoothstep", (2.0, 2.0, 3.0), 0.0),            # equal edges: 0, for any x
    ("smoothstep", (2.0, 2.0, 2.0), 0.0),
    ("smoothstep", (0.0, 1.0, 0.5), 0.5),
    ("min", (math.nan, 1.0), 1.0),                   # fmin / fmax pass over a NaN
    ("max", (1.0, math.nan), 1.0),
    ("saturate", (math.nan,), 0.0),
    ("clamp", (math.nan, -1.0, 1.0), -1.0),
    ("sign", (math.nan,), 0.0),
    ("sign", (-3.0,), -1.0),
    ("step", (1.0, 1.0), 1.0),                       # step(edge, x): x >= edge
    ("step", (1.0, 0.5), 0.0),
    ("fract", (-0.25,), 0.75),
    ("mix", (2.0, 4.0, 0.25), 2.5),
    ("pow", (0.0, -1.0), math.inf),
    ("pow", (-0.0, -1.0), -math.inf),
    ("/", (3.0, 0.0), 0.0),                          # x / 0 and x % 0 are 0
    ("%", (3.0, 0.0), 0.0),
    ("%", (-1.0, 3.0), 2.0),                         # floor modulo
    ("%", (1e308, 1e-308), -math.inf),
])
def test_ftrace_definitions(name, args, want):
    fn = FUNCTIONS.get(name) or OPERATORS[name]
    for got in (fn.scalar(*args), float(fn.array(*args))):
        assert got == want or (math.isnan(want) and math.isnan(got)), (name, args, got, want)


def _field(e):
    xs = np.array([[-4.0, 0.0, 2.0]])
    return e.eval_np((xs, np.zeros_like(xs), np.zeros_like(xs)), None, None)


def test_a_spatial_field_and_a_text_value_agree_at_the_edges():
    """The case that found the two tables: the same formula through Grid's text and through a field."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = _field(sqrt(X) + log(X) + smoothstep(Y, Z, X) + X / Y + X % Y)
    for i, x in enumerate((-4.0, 0.0, 2.0)):
        want = textvalue.expr(f"sqrt({x}) + log({x}) + smoothstep(0, 0, {x}) + {x} / 0 + {x} % 0", names={})
        assert got[0, i] == pytest.approx(want, rel=1e-15), x


def test_spatial_mod_emits_ftsl_mod():
    e = X % 2.0
    assert "%" in e.emit(("x", "y", "z"), None)
    assert _field(e).tolist() == [[0.0, 0.0, 0.0]]
    assert _field(smax(X, 1.0) % 3.0).tolist() == [[1.0, 1.0, 2.0]]


def test_textvalue_reads_the_shared_table():
    assert set(textvalue.FUNCTIONS) == set(FUNCTIONS)
    for name, (arity, fn) in textvalue.FUNCTIONS.items():
        assert (arity, fn) == (FUNCTIONS[name].arity, FUNCTIONS[name].scalar)
    assert ftslmath.OPERATORS["^"] is FUNCTIONS["pow"]


def test_text_values_need_no_numpy():
    """Reading text (loom.textvalue) and importing loom need no numpy: only a field's numeric evaluation does."""
    code = ("import sys; sys.modules['numpy'] = None; import loom, loom.textvalue as tv; "
            "print(tv.expr('sqrt(-4) + 7 % 0 + 3 / 0', names={}))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert r.returncode == 0 and r.stdout.strip() == "0.0", r.stderr[-800:]
