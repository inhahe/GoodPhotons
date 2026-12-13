"""loom.textvalue: FTSL's array spelling as text for Grid and any table input, its entries expressions over
names built into Signals -- and never run as Python (TODO 35, LOOM-GRID-STRING)."""
import math

import pytest

from loom import Clock, Const, Grid, Signal, Sine, TextValueError, arr, expr, vec


def at(v, clock):
    return v if isinstance(v, float) else v.at(clock)


CLOCKS = [Clock.at_frame(f, 24) for f in (0, 5, 11, 17)]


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


def test_names_come_from_names_then_the_callers_variables():
    a = Const(2.0)
    g = Grid("[[a  a*2] [3  4]]")
    assert [v.at(CLOCKS[0]) for v in g.values] == [2.0, 4.0, 3.0, 4.0]
    g = Grid("[[a  a*2] [3  4]]", names={"a": 10.0})    # names= wins over the variable
    assert [v.at(CLOCKS[0]) for v in g.values] == [10.0, 20.0, 3.0, 4.0]


def test_expression_entries_follow_their_signals():
    amp = Sine(cycles=1, amp=1.0)
    g = Grid("[[amp*2+1  sin(t*2*pi)] [clamp(amp, 0, 0.5)  mix(0, amp, 0.25)]]")
    for c in CLOCKS:
        a = amp.at(c)
        got = [v.at(c) for v in g.values]
        want = [a * 2 + 1, math.sin(c.t * 2 * math.pi), min(max(a, 0.0), 0.5), 0.25 * a]
        assert got == pytest.approx(want, abs=1e-12)
    assert all(isinstance(v, Signal) for v in g.values)


def test_numbers_alone_fold_at_once():
    assert expr("2*pi + 3^2") == pytest.approx(2 * math.pi + 9)
    assert isinstance(expr("2*pi"), float)


def test_spaces_inside_parentheses_stay_in_one_entry():
    b = Const(3.0)
    assert [at(v, CLOCKS[0]) for v in arr("[(b * 2)  1]")] == [6.0, 1.0]


def test_a_whole_power_of_a_signal_is_exact_for_either_sign():
    a = Const(-2.0)
    assert expr("a^2").at(CLOCKS[0]) == 4.0           # loom's sign-keeping Power would give -4
    assert expr("a^3").at(CLOCKS[0]) == -8.0
    assert expr("a^-1").at(CLOCKS[0]) == -0.5
    assert expr("a**2").at(CLOCKS[0]) == 4.0


def test_a_vector_signal_stands_alone_as_an_entry():
    v = vec(1.0, 2.0, 3.0)
    g = Grid("[v  v]")
    assert g.shape == (2,) and g.is_vector
    with pytest.raises(TextValueError, match="takes no arithmetic"):
        expr("v*2")


@pytest.mark.parametrize("text, says", [
    ("x.__class__", "attribute access"),
    ("().__class__.__bases__", "attribute access"),
    ('__import__("os")', "calling '__import__'"),
    ('open("x")', "calling 'open'"),
    ("(lambda: 1)()", "calling a computed function"),
    ("[1, 2][0]", "subscript"),
    ("1 < 2", "comparison"),
    ("sin(x=1)", "by position"),
    ('"a"', "not a number"),
    ("nope + 1", "unknown name 'nope'"),
])
def test_only_arithmetic_is_accepted(text, says):
    x = Const(1.0)  # noqa: F841 -- a name the refused expressions may reach for
    with pytest.raises(TextValueError, match=says.replace("(", r"\(")):
        expr(text)


def test_a_name_must_be_a_number_or_a_signal():
    table = [1, 2]  # noqa: F841
    with pytest.raises(TextValueError, match="'table' is a list"):
        expr("table + 1")
    with pytest.raises(TextValueError, match="'__builtins__' is a"):
        expr("__builtins__")


@pytest.mark.parametrize("text, says", [
    ("[[1 2][3]]", "ragged"),
    ("[[1 2] 3]", "mixes entries and arrays"),
    ("[1 2", "never closed"),
    ("1 2]", "no '\\[' before it"),
    ("[(1 2]", "never closed"),
    ("[]", "no entries|empty"),
    ("[1 b*] ", "not an expression"),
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
