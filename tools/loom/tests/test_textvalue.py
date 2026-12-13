"""loom.textvalue: FTSL's array spelling as text for Grid and any table input, its entries FTSL expressions
over names built into Signals -- read by FTSL's grammar, never run as Python (TODO 35, LOOM-GRID-STRING)."""
import math
import sys
import time

import numpy as np
import pytest

from loom import Clock, Const, GAIN, Grid, Signal, Sine, Target, TextValueError, arr, expr, mod, vec

CLOCKS = [Clock.at_frame(f, 24) for f in (0, 5, 11, 17)]
amp_global = Const(7.0)


def at(v, clock):
    return v if isinstance(v, float) else v.at(clock)


def test_text_and_lists_build_the_same_grid():
    a = Grid("[[1 2 3] [4 5 6]]")
    b = Grid([[1, 2, 3], [4, 5, 6]])
    assert a.shape == b.shape == (2, 3)
    assert [v.at(CLOCKS[0]) for v in a.values] == [v.at(CLOCKS[0]) for v in b.values]


def test_groups_side_by_side_are_one_more_axis():
    assert Grid("[1 2 3][4 5 6]").shape == (2, 3)      # as FTSL's value grammar reads it
    assert Grid("[[1 2][3 4]] ").shape == (2, 2)
    assert arr("1 2 3") == [1.0, 2.0, 3.0]              # no brackets at all: one axis
    assert arr("[1, 2, 3]") == [1.0, 2.0, 3.0]          # commas separate too


def test_a_comma_between_runs_separates_rows_as_in_ftsl():
    # loom.grammar.values: "the comma's role is decided by its operands"
    assert arr("[0 1 2, 3 4 5]") == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert arr("0 1 2, 3 4 5") == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]       # at the top as well
    assert Grid("[0 1 2, 3 4 5]").shape == (2, 3)
    assert arr("[[0 1, 2 3] [4 5, 6 7]]") == [[[0.0, 1.0], [2.0, 3.0]], [[4.0, 5.0], [6.0, 7.0]]]
    assert arr("[1, 2, 3]") == [1.0, 2.0, 3.0]                              # between lone entries, a separator
    assert arr("[1 2], [3 4]") == [[1.0, 2.0], [3.0, 4.0]]                  # between groups, a separator
    # groups side by side bind tighter than a comma, as a record's stop ladder reads them (COMMA-RULES)
    assert arr("[[1 2][3 4], [5 6][7 8]]") == [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
    assert arr("[1 2][3 4], [5 6][7 8]") == arr("[[[1 2][3 4]] [[5 6][7 8]]]")
    assert arr("[min(1, 2) 3, 4 5]") == [[1.0, 3.0], [4.0, 5.0]]            # a comma in parentheses is the entry's


def test_names_come_from_names_alone_when_given_else_the_callers_locals_then_globals():
    a = Const(2.0)
    b = Const(5.0)  # noqa: F841 -- a local that names= must hide
    g = Grid("[[a  a*2] [3  4]]")
    assert [v.at(CLOCKS[0]) for v in g.values] == [2.0, 4.0, 3.0, 4.0]
    g = Grid("[[a  a*2] [3  4]]", names={"a": 10.0})    # names= wins over the variable
    assert [v.at(CLOCKS[0]) for v in g.values] == [10.0, 20.0, 3.0, 4.0]
    with pytest.raises(TextValueError, match=r"unknown name 'b' \(not a key of names="):
        Grid("[[a  b] [3  4]]", names={"a": 10.0})      # given names= is the only place names come from
    with pytest.raises(TextValueError, match="unknown name 'amp_global'"):
        expr("amp_global + 1", names={})                 # an empty names= is given too
    assert isinstance(expr("sin(t*2*pi)", names={}), Signal)   # t and pi still resolve
    assert expr("amp_global + 1").at(CLOCKS[0]) == 8.0   # the module's global
    amp_global = Const(1.0)  # noqa: F841 -- a local of the same name wins over the global
    assert expr("amp_global + 1").at(CLOCKS[0]) == 2.0


def test_the_caller_is_the_frame_that_called_directly():
    q = Const(1.0)  # noqa: F841

    def helper(text):
        return expr(text)                                # its own frame is the caller, and q is not there

    with pytest.raises(TextValueError, match="unknown name 'q'"):
        helper("q + 1")

    def helper_with_names(text, **names):
        return expr(text, names)

    assert helper_with_names("q + 1", q=2.0) == 3.0


def test_t_and_pi_are_not_shadowed_by_the_callers_variables():
    t = 0.5  # noqa: F841 -- an ordinary loop variable must not freeze the animation
    pi = 3  # noqa: F841
    e = expr("sin(t*2*pi)")
    assert isinstance(e, Signal)
    for c in CLOCKS:
        assert e.at(c) == pytest.approx(math.sin(c.t * 2 * math.pi), abs=1e-12)
    assert expr("t + 1", names={"t": 2.0}) == 3.0         # names= can rebind it, deliberately


def test_expression_entries_follow_their_signals():
    amp = Sine(cycles=1, amp=1.0)
    g = Grid("[[amp*2+1  sin(t*2*pi)] [clamp(amp, 0, 0.5)  mix(0, amp, 0.25)]]")
    for c in CLOCKS:
        a = amp.at(c)
        got = [v.at(c) for v in g.values]
        want = [a * 2 + 1, math.sin(c.t * 2 * math.pi), min(max(a, 0.0), 0.5), 0.25 * a]
        assert got == pytest.approx(want, abs=1e-12)
    assert all(isinstance(v, Signal) for v in g.values)


@pytest.mark.parametrize("text, want", [
    ("-2^2", 4.0),            # FTSL: unary minus binds tighter than ^
    ("2^-1", 0.5),
    ("2^3^2", 512.0),         # ^ groups right to left
    ("1 + 2*3", 7.0),
    ("7 % 3", 1.0),
    ("-7 % 3", 2.0),          # floor modulo
    ("5 % 0", 0.0),           # FTSL's x % 0
    ("1/0", 0.0),             # FTSL's x / 0
    ("-3 / 0 + 1", 1.0),
    ("sqrt(-4)", 0.0),        # FTSL clamps sqrt's argument at 0
    ("step(0.5, 0.7)", 1.0),  # step(edge, x)
    ("smoothstep(0, 1, 0.5)", 0.5),
    ("saturate(1.5) + sign(-3) + fract(2.25)", 0.25),
    ("min(2, 3) + max(2, 3) + abs(-1)", 6.0),
    ("2*pi + 3^2", 2 * math.pi + 9),
])
def test_numbers_follow_ftsl_and_fold_at_once(text, want):
    v = expr(text)
    assert isinstance(v, float) and v == pytest.approx(want)


def test_ftsl_operators_on_signals():
    a = Const(-7.0)
    assert expr("a % 3").at(CLOCKS[0]) == 2.0
    assert expr("-a^2").at(CLOCKS[0]) == 49.0            # (-a)^2
    assert expr("smoothstep(-8, -6, a)").at(CLOCKS[0]) == 0.5


def test_division_follows_ftsl():
    a, z = Const(3.0), Const(0.0)
    assert expr("a / 0") == 0.0                          # FTSL's x / 0, at once
    assert expr("a / 4").at(CLOCKS[0]) == 0.75
    assert expr("a / z").at(CLOCKS[0]) == 0.0            # a Signal divisor: 0 where it is 0, never a raise
    assert expr("1 / z").at(CLOCKS[0]) == 0.0
    with pytest.raises(ValueError, match="FtslFn produced a non-finite value"):
        expr("z ^ -1").at(CLOCKS[0])                     # FTSL's pow(0, -1) is inf, not a division by zero


def test_a_signal_modulo_that_overflows_is_refused_as_any_non_finite_signal_is():
    a, b, z = Const(1e308), Const(1e-308), Const(0.0)
    with pytest.raises(ValueError, match="FtslFn produced a non-finite value"):
        expr("a % b").at(CLOCKS[0])                      # -inf, C's result, where math.floor raised OverflowError
    assert expr("a % z").at(CLOCKS[0]) == 0.0


def test_spaces_inside_parentheses_stay_in_one_entry():
    b = Const(3.0)
    assert [at(v, CLOCKS[0]) for v in arr("[(b * 2)  1]")] == [6.0, 1.0]


def test_a_whole_power_of_a_signal_is_exact_for_either_sign():
    a = Const(-2.0)
    assert expr("a^2").at(CLOCKS[0]) == 4.0               # loom's sign-keeping Power would give -4
    assert expr("a^3").at(CLOCKS[0]) == -8.0
    assert expr("a^-1").at(CLOCKS[0]) == -0.5
    b = Const(-1.0)
    assert expr("b^66").at(CLOCKS[0]) == 1.0              # no cap at which the sign goes wrong


def test_a_vector_signal_stands_alone_as_an_entry():
    v = vec(1.0, 2.0, 3.0)
    g = Grid("[v  v]")
    assert g.shape == (2,) and g.is_vector
    with pytest.raises(TextValueError, match="takes no arithmetic"):
        expr("v*2")


def test_numpy_scalars_and_axis_nodes_are_values():
    k = np.float32(0.5)  # noqa: F841
    n = np.int64(3)  # noqa: F841
    assert expr("k + n") == 3.5
    g = Target(GAIN, [mod(0.6 + 0.4 * Sine())], base=0.3)  # noqa: F841 -- a pin/mod node, as any value site takes
    v = expr("g * 2")
    assert isinstance(v, Signal)


@pytest.mark.parametrize("text, says", [
    ("x.__class__", "is not part of an expression"),
    ("().__class__.__bases__", "is not part of an expression"),
    ('__import__("os")', "is not part of an expression"),   # the quote never lexes
    ("__import__(1)", "calling '__import__'"),
    ("open(1)", "calling 'open'"),
    ("(lambda: 1)()", "is not part of an expression"),
    ("[1, 2][0]", "is not part of an expression"),
    ("1 < 2", "is not part of an expression"),
    ("sin(x=1)", "is not part of an expression"),
    ('"a"', "is not part of an expression"),
    ("a**2", "write '\\^'"),
    ("nope + 1", "unknown name 'nope'"),
    ("sin(1, 2)", "sin takes 1 argument, not 2"),
    ("2 3", "where the expression should have ended"),
    ("1 +", "ends too soon"),
    ("(1 + 2", "never closed"),
    ("1e400", "not a finite number"),
    ("2^1e400", "not a finite number"),
    ("1e308 % 1e-308", "not a finite number"),
])
def test_only_ftsl_expressions_are_accepted(text, says):
    x = Const(1.0)  # noqa: F841 -- a name the refused expressions may reach for
    a = Const(1.0)  # noqa: F841
    with pytest.raises(TextValueError, match=says.replace("(", r"\(")):
        expr(text)


def test_long_and_deep_texts_end_in_a_text_value_error():
    assert expr("+".join(["1"] * 5000)) == 5000.0          # a long chain is a loop, not a recursion
    with pytest.raises(TextValueError, match="nested more than"):
        expr("(" * 500 + "1" + ")" * 500)
    with pytest.raises(TextValueError, match="nested more than"):
        expr("-" * 1000 + "1")
    with pytest.raises(TextValueError, match="nested more than"):
        arr("[" * 500 + "1" + "]" * 500)
    with pytest.raises(TextValueError, match="nested more than"):
        expr("sin(" * 150 + "1" + ")" * 150)              # a call counts toward the depth too


def _frames() -> int:
    f, n = sys._getframe(), 0
    while f is not None:
        n += 1
        f = f.f_back
    return n


def test_a_stack_exhausted_before_the_depth_guard_ends_in_a_text_value_error():
    text = "(" * 150 + "1" + ")" * 150                    # within the depth guard
    assert expr(text) == 1.0

    def deep(k, fn, text):
        return fn(text) if k == 0 else deep(k - 1, fn, text)

    with pytest.raises(TextValueError, match=r"expression '\(\(\(.*recursion"):
        deep(sys.getrecursionlimit() - _frames() - 100, expr, text)   # with ~100 frames of stack to spare
    nested = "[" * 150 + "1" + "]" * 150
    assert arr(nested) is not None
    with pytest.raises(TextValueError, match=r"array '\[\[\[.*recursion"):
        deep(sys.getrecursionlimit() - _frames() - 100, arr, nested)


def test_a_big_table_parses_at_once_and_its_errors_quote_it_briefly():
    n = 256
    rows = [[repr((i * n + j) / 7.0 + 0.1) for j in range(n)] for i in range(n)]

    def text():
        return "[" + " ".join("[" + " ".join(r) + "]" for r in rows) + "]"

    t0 = time.perf_counter()
    v = arr(text())                                       # a table dumped with repr: 1.1 MB of text
    assert time.perf_counter() - t0 < 3.0                 # 12.8 s when every entry's label quoted the whole text
    assert len(v) == n and len(v[0]) == n and v[3][5] == (3 * n + 5) / 7.0 + 0.1
    rows[n - 1][n - 1] = "q"
    with pytest.raises(TextValueError) as err:
        arr(text())
    msg = str(err.value)
    assert "entry [255][255] 'q'" in msg and "unknown name 'q'" in msg
    assert len(msg) < 300, msg[:300]


def test_a_name_must_be_a_number_or_a_signal():
    table = [1, 2]  # noqa: F841
    with pytest.raises(TextValueError, match="'table' is a list"):
        expr("table + 1")
    with pytest.raises(TextValueError, match="'__builtins__' is a"):
        expr("__builtins__")
    inf = math.inf  # noqa: F841
    with pytest.raises(TextValueError, match="not a finite number"):
        expr("inf")
    with pytest.raises(TextValueError, match="'big' is too large"):
        expr("big + 1", names={"big": 10 ** 400})         # float() of it overflows


@pytest.mark.parametrize("text, says", [
    ("[[1 2][3]]", "ragged"),
    ("[1 2, 3]", "ragged"),                               # rows of unequal length
    ("[1,,2]", "comma with no entry before it"),
    ("[1 2,]", "comma with no entry after it"),
    ("[[1 2] 3]", "mixes entries and arrays"),
    ("[1 2", "never closed"),
    ("1 2]", "no '\\[' before it"),
    ("[(1 2]", "never closed"),
    ("[]", "no entries|empty"),
    ("[1 2*] ", "ends too soon"),
])
def test_array_text_errors_name_what_is_wrong(text, says):
    with pytest.raises(TextValueError, match=says):
        arr(text)


def test_an_error_names_the_entry():
    with pytest.raises(TextValueError, match=r"entry \[1\]\[0\] 'q\*2'.*unknown name 'q'"):
        arr("[[1 2] [q*2 3]]")


def test_names_is_only_for_text():
    with pytest.raises(TypeError, match="names= is for a Grid given as text"):
        Grid([[1, 2], [3, 4]], names={"a": 1})
