"""Text for loom values: FTSL's array spelling, its entries FTSL expressions over names.

    expr("b*2 + sin(t)")                   -> a Signal (or a float, where no Signal takes part)
    arr("[[a  b*2  3] [4  sin(t)  6]]")    -> nested lists of those: a table for Grid or any input taking one
    Grid("[[a  b*2  3] [4  sin(t)  6]]")   -> Grid takes the text itself

**An entry is an FTSL expression**, read by FTSL's own grammar (pattern.h's compiler), so a table copied
between a ``.ftsl`` file and loom means the same in both: numbers, names, ``+ - * / %`` and ``^``, parentheses,
and FTSL's functions of numbers -- ``abs sqrt sin cos tan exp log floor fract sign saturate`` (one argument),
``min max pow atan2 step`` (two), ``clamp mix smoothstep`` (three), each with FTSL's definition (``sqrt`` of a
negative is 0, ``step(edge, x)``, ``x % 0`` is 0, ``mix(a, b, k)`` is ``a + (b - a)*k``). The precedence is
FTSL's: unary minus binds tightest (``-2^2`` is 4), then ``^`` (right to left), then ``* / %``, then ``+ -``.

An entry builds the Signal DAG nodes that writing it in Python would build (``Add``, ``Mul``, ``Sin``, ``Cos``,
and a small node for FTSL's other functions), so a table of them animates like one written with Signals;
arithmetic on numbers alone is done at once. A whole power of a Signal is repeated multiplication, exact for
either sign.

**A name** is a key of ``names=``, else the caller's local variable, else its module's global (an enclosing
function's variables are not visible from the caller's frame: pass those in ``names=``). ``t`` (the loop's
phase in [0, 1) that every Signal reads, :class:`~loom.signals.core.Phase`) and ``pi`` are reserved: only
``names=`` can rebind them, so a caller's own ``t = k / frames`` does not freeze the animation. A name's value
is a number, a Signal, or an axis node a value site lowers (``pin``, ``mod``); a vector Signal may stand alone
as an entry, and takes no arithmetic.

**Parsed, never run.** Nothing here hands text to Python's ``eval``, ``exec`` or parser: the grammar above is
the whole language, so text read from a ``.ftsl`` file -- which people treat as data -- cannot run code.

The array follows FTSL's rules for an inline array literal: brackets nest and each level is an axis (the
nesting IS the shape, rectangular, C order); entries are separated by whitespace or commas outside
parentheses, so write ``b*2`` or ``(b * 2)``; and two or more groups side by side at the top are one more
axis, so ``[1 2 3][4 5 6]`` is 2 x 3, as FTSL's value grammar reads it.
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

def _pow(a: float, b: float) -> float:
    try:
        return math.pow(a, b)
    except ValueError:          # a negative base to a fractional power: std::pow's NaN
        return math.nan
    except OverflowError:
        return math.inf


def _smoothstep(e0: float, e1: float, x: float) -> float:
    tt = (x - e0) / (e1 - e0) if e1 != e0 else 0.0
    tt = min(1.0, max(0.0, tt))
    return tt * tt * (3.0 - 2.0 * tt)


FUNCTIONS: dict = {
    "abs": (1, abs),
    "sqrt": (1, lambda x: math.sqrt(max(0.0, x))),
    "sin": (1, math.sin),
    "cos": (1, math.cos),
    "tan": (1, math.tan),
    "exp": (1, lambda x: math.exp(x) if x < 709.0 else math.inf),
    "log": (1, lambda x: math.log(max(1e-300, x))),
    "floor": (1, math.floor),
    "fract": (1, lambda x: x - math.floor(x)),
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


def _mod(a: float, b: float) -> float:
    return a - b * math.floor(a / b) if b != 0.0 else 0.0


class FtslFn(Signal):
    """FTSL's function ``name`` of Signals (or ``%``, ``^``): a DAG node whose value is the function of its
    arguments' values, by FTSL's definition."""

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
    """Where an entry's names resolve: ``names=``; then, for any name but ``t`` and ``pi``, the caller's
    locals and its module's globals, looked up only when a name is met; then ``t`` and ``pi``."""

    RESERVED = ("t", "pi")

    def __init__(self, names: Optional[Mapping[str, Any]], frame) -> None:
        self.given = names or {}
        self.frame = frame
        self._t: Optional[Signal] = None

    def lookup(self, name: str, what: str) -> Any:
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
        raise TextValueError(f"{what}: unknown name {name!r} (give it in names=, or as a local or global "
                             f"variable of the caller)")


def _check_value(v: Any, name: str, what: str) -> Any:
    if isinstance(v, (Signal, VecSignal)):
        return v
    if isinstance(v, numbers.Real) and not isinstance(v, bool):
        f = float(v)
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


# ---- the expression grammar (FTSL's) ---------------------------------------------------------------------------

_TOKEN = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|([A-Za-z_]\w*)|(\*\*|[-+*/%^(),]))")
_PREC = {"+": 2, "-": 2, "*": 3, "/": 3, "%": 3, "^": 4}
_MAX_DEPTH = 200


def _lex(text: str, what: str) -> List[Tuple[str, str]]:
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
    """Precedence climbing over FTSL's operators, building values as it goes."""

    def __init__(self, toks, env: _Names, what: str) -> None:
        self.toks, self.env, self.what, self.i, self.depth = toks, env, what, 0, 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else ("end", "")

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def fail(self, msg: str):
        raise TextValueError(f"{self.what}: {msg}")

    def parse(self) -> Any:
        if not self.toks:
            self.fail("empty")
        v = self.binary(0)
        if self.peek()[0] != "end":
            self.fail(f"{self.peek()[1]!r} where the expression should have ended")
        return v

    def binary(self, min_prec: int) -> Any:
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            self.fail(f"nested more than {_MAX_DEPTH} deep")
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
            self.depth += 1
            if self.depth > _MAX_DEPTH:
                self.fail(f"nested more than {_MAX_DEPTH} deep")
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


def _finite(v: float, what: str, how: str) -> float:
    if not math.isfinite(v):
        raise TextValueError(f"{what}: {how} gives {v}, not a finite number")
    return v


def _scalar(v: Any, what: str) -> Value:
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


def _apply(op: str, a: Any, b: Any, what: str) -> Value:
    a, b = _scalar(a, what), _scalar(b, what)
    if isinstance(a, float) and isinstance(b, float):
        if op == "+":
            return _finite(a + b, what, "+")
        if op == "-":
            return _finite(a - b, what, "-")
        if op == "*":
            return _finite(a * b, what, "*")
        if op == "/":
            if b == 0.0:
                raise TextValueError(f"{what}: division by zero")
            return _finite(a / b, what, "/")
        if op == "%":
            return _mod(a, b)
        return _finite(_pow(a, b), what, f"{a:g} ^ {b:g}")
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        if isinstance(b, float) and b == 0.0:
            raise TextValueError(f"{what}: division by zero")
        return a / b
    if op == "%":
        return FtslFn("%", _mod, (a, b))
    if isinstance(b, float) and b.is_integer() and isinstance(a, Signal):
        n = int(b)
        if n == 0:
            return 1.0
        if abs(n) > 2 ** 31:
            raise TextValueError(f"{what}: the exponent {n} is too large")
        p = _whole_power(a, abs(n))
        return p if n > 0 else 1.0 / p
    return FtslFn("^", _pow, (a, b))


def _entry(text: str, env: _Names, what: str) -> Any:
    return _Parser(_lex(text, what), env, what).parse()


def _caller(depth: int):
    try:
        return sys._getframe(depth + 1)
    except ValueError:
        return None


def expr(text: str, names: Optional[Mapping[str, Any]] = None, *, _depth: int = 1) -> Any:
    """``text`` as one FTSL expression: a float where it is numbers alone, else a Signal (a vector Signal where
    it is that name alone). Names resolve from ``names``, then the caller's variables, then ``t`` and ``pi``."""
    env = _Names(names, _caller(_depth))
    return _entry(text.strip(), env, f"expression {text.strip()!r}")


# ---- arrays -------------------------------------------------------------------------------------------------------

def _tokens(text: str) -> List[str]:
    """``[``, ``]`` and entries: an entry runs to whitespace, a comma or a bracket, outside parentheses."""
    out: List[str] = []
    cur: List[str] = []
    depth = 0

    def flush():
        if cur:
            out.append("".join(cur))
            cur.clear()
    for ch in text:
        if depth == 0 and ch in "[]":
            flush()
            out.append(ch)
        elif depth == 0 and (ch.isspace() or ch == ","):
            flush()
        else:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    raise TextValueError(f"array {text.strip()!r}: a ')' with no '(' before it")
            cur.append(ch)
    if depth:
        raise TextValueError(f"array {text.strip()!r}: a '(' that is never closed")
    flush()
    return out


def arr(text: str, names: Optional[Mapping[str, Any]] = None, *, _depth: int = 1) -> List[Any]:
    """``text`` in FTSL's array spelling as nested lists (one level an axis), each entry built as :func:`expr`
    builds one. Raises :class:`TextValueError` naming the entry, for a ragged array, or for unbalanced
    brackets."""
    env = _Names(names, _caller(_depth))
    toks = _tokens(text)
    where = f"array {text.strip()!r}"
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
        """Items up to the matching ']' (or the end, at the top): all arrays or all entries."""
        nonlocal pos
        if nest > _MAX_DEPTH:
            raise TextValueError(f"{where}: nested more than {_MAX_DEPTH} deep")
        items: List[Any] = []
        kinds = set()
        while pos < len(toks):
            tok = toks[pos]
            if tok == "]":
                return items
            pos += 1
            if tok == "[":
                sub = level(f"{path}[{len(items)}]", nest + 1)
                if pos >= len(toks) or toks[pos] != "]":
                    raise TextValueError(f"{where}: a '[' that is never closed")
                pos += 1
                items.append(sub)
                kinds.add("array")
            else:
                items.append(_entry(tok, env, f"{where}, entry {path}[{len(items)}] {tok!r}"))
                kinds.add("entry")
            if len(kinds) > 1:
                raise TextValueError(f"{where}: {path or 'the top'} mixes entries and arrays")
        return items

    value = level("", 0)
    if pos < len(toks):
        raise TextValueError(f"{where}: a ']' with no '[' before it")
    if not value:
        raise TextValueError(f"{where}: no entries")
    _rectangular(value, where)
    return value


def _rectangular(value: Any, where: str) -> None:
    def shape(v, path):
        if not isinstance(v, list):
            return ()
        if not v:
            raise TextValueError(f"{where}: {path or 'the array'} is empty")
        first = shape(v[0], f"{path}[0]")
        for i, c in enumerate(v[1:], 1):
            s = shape(c, f"{path}[{i}]")
            if s != first:
                raise TextValueError(f"{where}: ragged: {path}[{i}] has shape {s}, {path}[0] {first} "
                                     "(an array is rectangular; a Scatter holds ragged data)")
        return (len(v),) + first
    shape(value, "")


__all__ = ["expr", "arr", "TextValueError", "FUNCTIONS", "FtslFn"]
