"""Text for loom values: FTSL's array spelling, its entries FTSL expressions over names.

    expr("b*2 + sin(t)")                   -> a Signal (or a float, where no Signal takes part)
    arr("[[a  b*2  3] [4  sin(t)  6]]")    -> nested lists of those: a table for Grid or any input taking one
    Grid("[[a  b*2  3] [4  sin(t)  6]]")   -> Grid takes the text itself

**An entry is an FTSL expression**, read by FTSL's own grammar (pattern.h's compiler), so a table copied
between a ``.ftsl`` file and loom means the same in both: numbers, names, ``+ - * / %`` and ``^``, parentheses,
and FTSL's functions of numbers -- ``abs sqrt sin cos tan exp log floor fract sign saturate`` (one argument),
``min max pow atan2 step`` (two), ``clamp mix smoothstep`` (three), each with FTSL's definition (``sqrt`` of a
negative is 0, ``step(edge, x)``, ``x / 0`` and ``x % 0`` are 0, ``mix(a, b, k)`` is ``a + (b - a)*k``). The
precedence is FTSL's: unary minus binds tightest (``-2^2`` is 4), then ``^`` (right to left), then ``* / %``,
then ``+ -``.

An entry builds the Signal DAG nodes that writing it in Python would build (``Add``, ``Mul``, ``Sin``, ``Cos``,
and a small node, :class:`FtslFn`, for FTSL's other functions and for a division by a Signal: 0 wherever that
Signal is 0), so a table of them animates like one written with Signals; arithmetic on numbers alone is done
at once, and a result that is not a finite number is refused. A whole positive power of a Signal is repeated
multiplication, exact for either sign; any other power is FTSL's ``pow``.

**A name.** When ``names=`` is given (even ``{}``), a name is a key of it and nothing else: pass it for text
read from a file, so that the text can reach only the names you chose. When ``names`` is omitted, a name is a
local variable of the caller, else a global of the caller's module -- where the caller is the frame that called
``expr``, ``arr`` or ``Grid`` directly, so a helper between your code and them should pass ``names=``; an
enclosing function's variables are not visible from that frame either. ``t`` (the loop's phase that every
Signal reads, :class:`~loom.signals.core.Phase`) and ``pi`` are reserved: only ``names=`` can rebind them, so a
caller's own ``t = k / frames`` does not freeze the animation. A name's value is a number, a Signal, or an axis
node a value site lowers (``pin``, ``mod``); a vector Signal may stand alone as an entry, and takes no
arithmetic.

**The one place loom and FTSL differ: ``t``.** Here it is loom's loop phase, in [0, 1). FTSL-TIME (TODO.md
item 36) will make FTSL's own ``t`` a time in seconds, so a table that reads ``t`` will not mean the same in a
``.ftsl`` file once that lands.

**Parsed, never run.** Nothing here hands text to Python's ``eval``, ``exec`` or parser: the grammar above is
the whole language, so text read from a ``.ftsl`` file -- which people treat as data -- cannot run code.
Every malformed text ends in :class:`TextValueError`, naming the entry.

The array follows FTSL's rules for an inline array literal and its value grammar
(:mod:`loom.grammar.values`): brackets nest and each level is an axis (the nesting IS the shape, rectangular,
C order); entries are separated by whitespace outside parentheses, so write ``b*2`` or ``(b * 2)``; two or more
groups side by side at the top are one more axis, so ``[1 2 3][4 5 6]`` is 2 x 3. **A comma's role is decided
by its operands**, at any level: between lone entries it only separates them (``[1, 2, 3]`` is one axis of 3),
while between runs of space-separated entries it separates rows (``[0 1 2, 3 4 5]``, and ``0 1 2, 3 4 5`` at
the top, are 2 x 3; runs of unequal length are ragged). Between bracket groups a comma is just a separator.
"""

from __future__ import annotations

import math
import numbers
import re
import sys
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple, Union

from .signals.core import Cache, Clock, Cos, Phase, Signal, Sin, as_signal, lower_axsignal
from .signals.vector import VecSignal

Value = Union[float, Signal]


class TextValueError(ValueError):
    """Text that is not a value loom can build: the message names the entry and what is wrong with it."""


# ---- FTSL's functions of numbers, with FTSL's definitions (pattern.h evalPattern) ----------------------------
# Each gives what the C function gives for finite arguments where Python's would raise instead (an overflow, a
# zero to a negative power), so neither the constant fold nor an FtslFn node meets a Python exception: the fold
# refuses a non-finite result, and the node's Signal.at refuses one as every loom Signal does.

def _floor(x: float) -> float:
    """C's ``floor``: inf and NaN pass through, where ``math.floor`` raises."""
    return float(math.floor(x)) if math.isfinite(x) else x


def _exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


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
    tt = min(1.0, max(0.0, tt))
    return tt * tt * (3.0 - 2.0 * tt)


def _div(a: float, b: float) -> float:
    """FTSL's ``a / b`` (pattern.h ``Div``): 0 for a zero divisor."""
    return a / b if b != 0.0 else 0.0


def _mod(a: float, b: float) -> float:
    """FTSL's ``a % b`` (pattern.h ``Mod``): floor modulo, 0 for a zero divisor. A quotient that overflows
    gives C's result (``1e308 % 1e-308`` is -inf), not an exception."""
    return a - b * _floor(a / b) if b != 0.0 else 0.0


FUNCTIONS: dict = {
    "abs": (1, abs),
    "sqrt": (1, lambda x: math.sqrt(max(0.0, x))),
    "sin": (1, math.sin),
    "cos": (1, math.cos),
    "tan": (1, math.tan),
    "exp": (1, _exp),
    "log": (1, lambda x: math.log(max(1e-300, x))),
    "floor": (1, _floor),
    "fract": (1, lambda x: x - _floor(x)),
    "sign": (1, lambda x: float((x > 0.0) - (x < 0.0))),
    "saturate": (1, lambda x: min(1.0, max(0.0, x))),
    "min": (2, min),
    "max": (2, max),
    "pow": (2, _pow),
    "atan2": (2, math.atan2),
    "step": (2, lambda edge, x: 1.0 if x >= edge else 0.0),
    "clamp": (3, lambda x, lo, hi: min(hi, max(lo, x))),
    "mix": (3, lambda a, b, k: a + (b - a) * k),
    "smoothstep": (3, _smoothstep),
}


class FtslFn(Signal):
    """FTSL's function ``name`` of Signals (or ``/``, ``%``, ``^``): a DAG node whose value is the function of
    its arguments' values, by FTSL's definition."""

    def __init__(self, name: str, fn: Callable[..., float], args: Sequence[Value]) -> None:
        super().__init__()
        self.name = name
        self.fn = fn
        self.args = tuple(as_signal(a) for a in args)

    def children(self) -> Tuple[Signal, ...]:
        return self.args

    def _eval(self, clock: Clock, cache: Optional[Cache]) -> float:
        return float(self.fn(*[a.at(clock, cache) for a in self.args]))


# ---- names ------------------------------------------------------------------------------------------------------

class _Names:
    """Where an entry's names resolve: ``names=`` alone when it is given; else, for any name but ``t`` and
    ``pi``, the caller's locals and its module's globals, looked up only when a name is met; then ``t`` and
    ``pi``."""

    RESERVED = ("t", "pi")

    def __init__(self, names: Optional[Mapping[str, Any]], frame) -> None:
        self.given: Mapping[str, Any] = {} if names is None else names
        self.strict = names is not None
        self.frame = None if self.strict else frame
        self._t: Optional[Signal] = None

    def lookup(self, name: str, what: Any) -> Any:
        if name in self.given:
            return _check_value(self.given[name], name, what)
        if name not in self.RESERVED and self.frame is not None:
            for scope in (self.frame.f_locals, self.frame.f_globals):
                if name in scope:
                    return _check_value(scope[name], name, what)
        if name == "t":
            if self._t is None:
                self._t = Phase()
            return self._t
        if name == "pi":
            return math.pi
        if self.strict:
            raise TextValueError(f"{what}: unknown name {name!r} (not a key of names=, which is where names "
                                 f"come from when it is given)")
        raise TextValueError(f"{what}: unknown name {name!r} (give it in names=, or as a local or global "
                             f"variable of the caller)")


def _check_value(v: Any, name: str, what: Any) -> Any:
    if isinstance(v, (Signal, VecSignal)):
        return v
    if isinstance(v, numbers.Real) and not isinstance(v, bool):
        try:
            f = float(v)
        except OverflowError:
            raise TextValueError(f"{what}: {name!r} is too large to be a finite number") from None
        if not math.isfinite(f):
            raise TextValueError(f"{what}: {name!r} is {f}, not a finite number")
        return f
    try:
        lowered = lower_axsignal(v)   # pin/mod and the other axis nodes a value site lowers
    except (TypeError, ValueError) as err:
        raise TextValueError(f"{what}: {name!r}: {err}") from None
    if lowered is not None:
        return lowered
    raise TextValueError(f"{what}: {name!r} is a {type(v).__name__}, not a number or a Signal")


# ---- error labels -------------------------------------------------------------------------------------------------

_QUOTE_MAX = 60


def _quote(text: str) -> str:
    """``text`` quoted for a message, cut to its first 60 characters."""
    s = text.strip()
    if len(s) <= _QUOTE_MAX:
        return repr(s)
    return f"{s[:_QUOTE_MAX]!r}... ({len(s)} characters)"


class _EntryLabel:
    """The label an array entry's errors start with, built only when one is raised: an array holds tens of
    thousands of entries, and only a failing one needs its label."""

    __slots__ = ("where", "path", "tok")

    def __init__(self, where: str, path: str, tok: str) -> None:
        self.where, self.path, self.tok = where, path, tok

    def __str__(self) -> str:
        return f"{self.where}, entry {self.path} {_quote(self.tok)}"


# ---- the expression grammar (FTSL's) ---------------------------------------------------------------------------

_NUM = r"(?:\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)"
_TOKEN = re.compile(rf"\s*(?:({_NUM})|([A-Za-z_]\w*)|(\*\*|[-+*/%^(),]))")
_PLAIN_NUMBER = re.compile(rf"[+-]?{_NUM}")
_PREC = {"+": 2, "-": 2, "*": 3, "/": 3, "%": 3, "^": 4}
_MAX_DEPTH = 200


def _lex(text: str, what: Any) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise TextValueError(f"{what}: {text[pos:].strip()[:20]!r} is not part of an expression")
        num, name, op = m.groups()
        if op == "**":
            raise TextValueError(f"{what}: '**' is not FTSL's power: write '^'")
        out.append(("num", num) if num else ("name", name) if name else ("op", op))
        pos = m.end()
    return out


class _Parser:
    """Precedence climbing over FTSL's operators, building values as it goes. Every construct that recurses
    (a binary operand, a unary minus, a function call) counts toward ``_MAX_DEPTH``."""

    def __init__(self, toks, env: _Names, what: Any) -> None:
        self.toks, self.env, self.what, self.i, self.depth = toks, env, what, 0, 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else ("end", "")

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def fail(self, msg: str):
        raise TextValueError(f"{self.what}: {msg}")

    def enter(self) -> None:
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            self.fail(f"nested more than {_MAX_DEPTH} deep")

    def parse(self) -> Any:
        if not self.toks:
            self.fail("empty")
        v = self.binary(0)
        if self.peek()[0] != "end":
            self.fail(f"{self.peek()[1]!r} where the expression should have ended")
        return v

    def binary(self, min_prec: int) -> Any:
        self.enter()
        lhs = self.unary()
        while True:
            kind, op = self.peek()
            if kind != "op" or op not in _PREC or _PREC[op] < min_prec:
                break
            self.take()
            prec = _PREC[op]
            rhs = self.binary(prec if op == "^" else prec + 1)   # ^ groups right to left
            lhs = _apply(op, lhs, rhs, self.what)
        self.depth -= 1
        return lhs

    def unary(self) -> Any:
        kind, op = self.peek()
        if kind == "op" and op in "+-":
            self.take()
            self.enter()
            v = _scalar(self.unary(), self.what)      # binds tighter than ^: -2^2 is (-2)^2
            self.depth -= 1
            return -v if op == "-" else v
        return self.primary()

    def primary(self) -> Any:
        kind, val = self.take()
        if kind == "num":
            f = float(val)
            if not math.isfinite(f):
                self.fail(f"{val} is not a finite number")
            return f
        if kind == "name":
            if self.peek() == ("op", "("):
                return self.call(val)
            return self.env.lookup(val, self.what)
        if (kind, val) == ("op", "("):
            v = self.binary(0)
            if self.take() != ("op", ")"):
                self.fail("a '(' that is never closed")
            return v
        self.fail("an expression ends too soon" if kind == "end" else f"{val!r} where a value should be")

    def call(self, name: str) -> Any:
        if name not in FUNCTIONS:
            self.fail(f"calling {name!r} is not allowed (FTSL's functions: {', '.join(FUNCTIONS)})")
        self.enter()
        self.take()                                     # (
        args: List[Any] = []
        if self.peek() != ("op", ")"):
            while True:
                args.append(_scalar(self.binary(0), self.what))
                if self.peek() == ("op", ","):
                    self.take()
                    continue
                break
        if self.take() != ("op", ")"):
            self.fail(f"{name}( is never closed")
        self.depth -= 1
        arity, fn = FUNCTIONS[name]
        if len(args) != arity:
            self.fail(f"{name} takes {arity} argument{'s' if arity > 1 else ''}, not {len(args)}")
        if all(isinstance(a, float) for a in args):
            return _finite(float(fn(*args)), self.what, name)
        if name == "sin":
            return Sin(as_signal(args[0]))
        if name == "cos":
            return Cos(as_signal(args[0]))
        return FtslFn(name, fn, args)


def _finite(v: float, what: Any, how: str) -> float:
    if not math.isfinite(v):
        raise TextValueError(f"{what}: {how} gives {v}, not a finite number")
    return v


def _scalar(v: Any, what: Any) -> Value:
    if isinstance(v, (float, Signal)):
        return v
    raise TextValueError(f"{what}: a vector Signal takes no arithmetic here (use it as an entry by itself)")


def _whole_power(base: Signal, n: int) -> Signal:
    """``base ^ n`` for a whole ``n >= 1`` by repeated squaring: exact for either sign of ``base``."""
    acc: Optional[Signal] = None
    sq = base
    while n:
        if n & 1:
            acc = sq if acc is None else acc * sq
        n >>= 1
        if n:
            sq = sq * sq
    return acc


_NUMERIC_OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": _div,
    "%": _mod,
    "^": _pow,
}


def _apply(op: str, a: Any, b: Any, what: Any) -> Value:
    a, b = _scalar(a, what), _scalar(b, what)
    if isinstance(a, float) and isinstance(b, float):
        return _finite(_NUMERIC_OPS[op](a, b), what, f"{a:g} {op} {b:g}")
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        if isinstance(b, float):       # a Signal over a number: loom's Div by a nonzero one, FTSL's x / 0 = 0
            return a / b if b != 0.0 else 0.0
        return FtslFn("/", _div, (a, b))
    if op == "%":
        return FtslFn("%", _mod, (a, b))
    if isinstance(b, float) and b.is_integer() and isinstance(a, Signal) and 0.0 <= b <= 2.0 ** 31:
        return 1.0 if b == 0.0 else _whole_power(a, int(b))
    return FtslFn("^", _pow, (a, b))


def _entry(text: str, env: _Names, what: Any) -> Any:
    """One FTSL expression, built. Any error ends in TextValueError naming the entry: a text nested deep enough
    to exhaust Python's stack before the depth guard, or an overflow, as much as a malformed one."""
    try:
        return _Parser(_lex(text, what), env, what).parse()
    except (RecursionError, OverflowError) as err:
        raise TextValueError(f"{what}: {err}") from None


def _caller(depth: int):
    try:
        return sys._getframe(depth + 1)
    except ValueError:
        return None


def expr(text: str, names: Optional[Mapping[str, Any]] = None, *, _depth: int = 1) -> Any:
    """``text`` as one FTSL expression: a float where it is numbers alone, else a Signal (a vector Signal where
    it is that name alone). Names resolve from ``names`` alone when it is given (even ``{}``: pass it for text
    read from a file); when it is omitted, from the locals, then the module globals, of the frame that called
    this function directly. ``t`` and ``pi`` are reserved (module docstring)."""
    env = _Names(names, _caller(_depth) if names is None else None)
    return _entry(text.strip(), env, f"expression {_quote(text)}")


# ---- arrays -------------------------------------------------------------------------------------------------------

_SPACE = re.compile(r"\s*")
_PLAIN = re.compile(r"[^\s\[\],()]*")
_NOT_PAREN = re.compile(r"[^()]*")


def _tokens(text: str, where: str) -> List[str]:
    """``[``, ``]``, ``,`` and entries: an entry runs to whitespace, a comma or a bracket, outside
    parentheses."""
    out: List[str] = []
    i, n = 0, len(text)
    while True:
        i = _SPACE.match(text, i).end()
        if i >= n:
            return out
        ch = text[i]
        if ch in "[],":
            out.append(ch)
            i += 1
            continue
        if ch == ")":
            raise TextValueError(f"{where}: a ')' with no '(' before it")
        start = i
        while True:
            i = _PLAIN.match(text, i).end()
            if i >= n or text[i] != "(":
                break
            depth = 0
            while True:                       # to the matching ')'
                i = _NOT_PAREN.match(text, i).end()
                if i >= n:
                    raise TextValueError(f"{where}: a '(' that is never closed")
                depth += 1 if text[i] == "(" else -1
                i += 1
                if depth == 0:
                    break
        out.append(text[start:i])


def _structure(toks: List[str], where: str) -> List[Any]:
    """The bracket tree of ``toks``, its leaves the entries' text: one list a level, with FTSL's comma rule
    applied (between runs of space-separated entries a comma separates rows)."""
    # One group spanning the whole text is the outermost axis itself, so its contents are the top level;
    # several groups side by side (or bare entries) are one more axis.
    if toks and toks[0] == "[":
        depth = 0
        for i, tok in enumerate(toks):
            depth += 1 if tok == "[" else -1 if tok == "]" else 0
            if depth == 0:
                if i == len(toks) - 1:
                    toks = toks[1:-1]
                break
    pos = 0

    def level(path: str, nest: int) -> List[Any]:
        """Items up to the matching ']' (or the end, at the top): all arrays or all entries. Entries come
        in comma-separated runs; a run of two or more entries beside another run makes each run a row."""
        nonlocal pos
        if nest > _MAX_DEPTH:
            raise TextValueError(f"{where}: nested more than {_MAX_DEPTH} deep")
        runs: List[List[Any]] = [[]]
        count = 0
        arrays = entries = False
        while pos < len(toks):
            tok = toks[pos]
            if tok == "]":
                break
            pos += 1
            if tok == ",":
                if not runs[-1]:
                    raise TextValueError(f"{where}: at {path or 'the top'}, a comma with no entry before it")
                runs.append([])
                continue
            if tok == "[":
                sub = level(f"{path}[{count}]", nest + 1)
                if pos >= len(toks) or toks[pos] != "]":
                    raise TextValueError(f"{where}: a '[' that is never closed")
                pos += 1
                runs[-1].append(sub)
                arrays = True
            else:
                runs[-1].append(tok)
                entries = True
            count += 1
            if arrays and entries:
                raise TextValueError(f"{where}: {path or 'the top'} mixes entries and arrays")
        if len(runs) > 1 and not runs[-1]:
            raise TextValueError(f"{where}: at {path or 'the top'}, a comma with no entry after it")
        if arrays or len(runs) == 1 or all(len(r) == 1 for r in runs):
            return [item for run in runs for item in run]
        return runs

    value = level("", 0)
    if pos < len(toks):
        raise TextValueError(f"{where}: a ']' with no '[' before it")
    return value


def arr(text: str, names: Optional[Mapping[str, Any]] = None, *, _depth: int = 1) -> List[Any]:
    """``text`` in FTSL's array spelling as nested lists (one level an axis), each entry built as :func:`expr`
    builds one, its names resolved as there. Raises :class:`TextValueError` naming the entry, for a ragged
    array, or for unbalanced brackets."""
    env = _Names(names, _caller(_depth) if names is None else None)
    where = f"array {_quote(text)}"

    def build(items: List[Any], path: str) -> List[Any]:
        out: List[Any] = []
        for i, item in enumerate(items):
            if isinstance(item, list):
                out.append(build(item, f"{path}[{i}]"))
            elif _PLAIN_NUMBER.fullmatch(item) and math.isfinite(f := float(item)):
                out.append(f)                 # a plain number, as the grammar would read it, without the parse
            else:
                out.append(_entry(item, env, _EntryLabel(where, f"{path}[{i}]", item)))
        return out

    try:
        value = _structure(_tokens(text, where), where)
        if not value:
            raise TextValueError(f"{where}: no entries")
        _rectangular(value, where)
        return build(value, "")
    except RecursionError as err:      # nesting within the guard, from a caller already deep in its stack
        raise TextValueError(f"{where}: {err}") from None


def _rectangular(value: Any, where: str) -> None:
    """Refuse a ragged ``value`` (nested lists from :func:`_structure`, whose every list holds lists alone or
    entries alone)."""
    def shape(v, path):
        if not v:
            raise TextValueError(f"{where}: {path or 'the array'} is empty")
        if not isinstance(v[0], list):
            return (len(v),)
        first = shape(v[0], f"{path}[0]")
        for i, c in enumerate(v[1:], 1):
            s = shape(c, f"{path}[{i}]")
            if s != first:
                raise TextValueError(f"{where}: ragged: {path}[{i}] has shape {s}, {path}[0] {first} "
                                     "(an array is rectangular; a Scatter holds ragged data)")
        return (len(v),) + first
    shape(value, "")


__all__ = ["expr", "arr", "TextValueError", "FUNCTIONS", "FtslFn"]
