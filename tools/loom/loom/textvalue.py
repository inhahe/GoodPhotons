"""Text for loom values: FTSL's array spelling, its entries expressions over names.

    expr("b*2 + sin(t)")                   -> a Signal (or a float, where no Signal takes part)
    arr("[[a  b*2  3] [4  sin(t)  6]]")    -> nested lists of those: a table for Grid or any input taking one
    Grid("[[a  b*2  3] [4  sin(t)  6]]")   -> Grid takes the text itself

An entry is an expression: numbers, names, ``+ - * /``, ``^`` (or ``**``), unary minus, parentheses, and the
functions ``sin``, ``cos`` (radians), ``clamp(x, lo, hi)`` and ``mix(a, b, k)`` (``a*(1-k) + b*k``). It builds the
Signal DAG nodes that writing it in Python would build (``Add``, ``Mul``, ``Sin``, ...), so a table of them
animates like one written with Signals, and arithmetic on numbers alone is done at once.

A name is, in order: a key of ``names=``; the calling code's variable of that name, as an f-string sees it (its
locals, then its module's globals); ``t``, the loop's phase in [0, 1) that every Signal reads; ``pi``. Its value
must be a number or a Signal; a vector Signal may stand alone as an entry, but takes no arithmetic.

**No ``eval()``.** In a loom file it would add no risk, since the file is Python and can do anything already;
but loom also reads ``.ftsl`` files, which people treat as data, and a string read from one must never run
code. So the text is parsed by Python's ``ast`` and walked by an evaluator that knows only the nodes above:
attribute access, subscripts, imports, lambdas, comprehensions and keyword arguments are refused, which also
shuts out the ``().__class__`` routes around a "safe" eval.

The array follows FTSL's rules for an inline array literal: brackets nest and each level is an axis (the
nesting IS the shape, rectangular, C order); entries are separated by whitespace or commas outside
parentheses, so write ``b*2`` or ``(b * 2)``; and two or more groups side by side at the top are one more
axis, so ``[1 2 3][4 5 6]`` is 2 x 3, as FTSL's value grammar reads it.
"""

from __future__ import annotations

import ast
import math
import sys
from typing import Any, Dict, List, Mapping, Optional, Union

from .signals.core import Clamp, Cos, Mix, Power, Signal, Sin, TimeFn, as_signal
from .signals.vector import VecSignal

Value = Union[float, Signal]

FUNCTIONS = ("sin", "cos", "clamp", "mix")


class TextValueError(ValueError):
    """Text that is not a value loom can build: the message names the entry and what is wrong with it."""


def _phase() -> Signal:
    return TimeFn(lambda t: t)


class _Names:
    """Where an entry's names resolve: ``names=``, then the caller's locals and globals, then ``t`` and ``pi``."""

    def __init__(self, names: Optional[Mapping[str, Any]], frame) -> None:
        self.given = dict(names or {})
        self.locals = dict(frame.f_locals) if frame is not None else {}
        self.globals = frame.f_globals if frame is not None else {}
        self._t: Optional[Signal] = None

    def lookup(self, name: str, what: str) -> Any:
        for scope in (self.given, self.locals, self.globals):
            if name in scope:
                return _check_value(scope[name], name, what)
        if name == "t":
            if self._t is None:
                self._t = _phase()
            return self._t
        if name == "pi":
            return math.pi
        raise TextValueError(f"{what}: unknown name {name!r} (give it in names=, or as a variable of the caller)")


def _check_value(v: Any, name: str, what: str) -> Any:
    if isinstance(v, bool) or not isinstance(v, (int, float, Signal)):
        if isinstance(v, VecSignal):
            return v
        raise TextValueError(f"{what}: {name!r} is a {type(v).__name__}, not a number or a Signal")
    return float(v) if isinstance(v, (int, float)) else v


def _scalar(v: Any, what: str) -> Value:
    if isinstance(v, (float, Signal)):
        return v
    raise TextValueError(f"{what}: a vector Signal takes no arithmetic here (use it as an entry by itself)")


def _number(v: Any, what: str, role: str) -> float:
    if isinstance(v, float):
        return v
    raise TextValueError(f"{what}: {role} must be a number, not a Signal")


def _power(base: Value, exp: Value, what: str) -> Value:
    e = _number(exp, what, "an exponent")
    if isinstance(base, float):
        try:
            r = math.pow(base, e)
        except (ValueError, OverflowError) as err:
            raise TextValueError(f"{what}: {base!r} ^ {e!r}: {err}") from None
        return r
    if e == 0.0:
        return 1.0
    whole = float(e).is_integer() and abs(e) <= 64
    if whole:
        # Repeated multiplication (by squaring): exact x^n for every sign of x, which loom's sign-keeping
        # Power is not for an even n.
        n, acc, sq = int(abs(e)), None, base
        while n:
            if n & 1:
                acc = sq if acc is None else acc * sq
            n >>= 1
            if n:
                sq = sq * sq
        return acc if e > 0 else 1.0 / acc
    p = Power(as_signal(base), abs(e), unipolar=False)   # a Signal to a non-whole power keeps its sign
    return p if e > 0 else 1.0 / p


def _call(name: str, args: List[Value], what: str) -> Value:
    if name in ("sin", "cos"):
        if len(args) != 1:
            raise TextValueError(f"{what}: {name} takes one argument, not {len(args)}")
        x = args[0]
        if isinstance(x, float):
            return math.sin(x) if name == "sin" else math.cos(x)
        return Sin(x) if name == "sin" else Cos(x)
    if name == "clamp":
        if len(args) != 3:
            raise TextValueError(f"{what}: clamp takes (x, lo, hi), not {len(args)} arguments")
        x, lo, hi = args[0], _number(args[1], what, "clamp's lo"), _number(args[2], what, "clamp's hi")
        if lo > hi:
            raise TextValueError(f"{what}: clamp's lo {lo:g} is above its hi {hi:g}")
        return min(max(x, lo), hi) if isinstance(x, float) else Clamp(x, lo, hi)
    if name == "mix":
        if len(args) != 3:
            raise TextValueError(f"{what}: mix takes (a, b, k), not {len(args)} arguments")
        a, b, k = args
        if isinstance(a, float) and isinstance(b, float) and isinstance(k, float):
            return a * (1.0 - k) + b * k
        return Mix(as_signal(a), as_signal(b), k)
    raise TextValueError(f"{what}: unknown function {name!r} (have {', '.join(FUNCTIONS)})")


_KIND = {
    ast.Attribute: "attribute access", ast.Subscript: "a subscript", ast.Lambda: "a lambda",
    ast.ListComp: "a comprehension", ast.GeneratorExp: "a comprehension", ast.Compare: "a comparison",
    ast.BoolOp: "and/or", ast.IfExp: "an if-expression", ast.Starred: "unpacking",
}


def _walk(node: ast.AST, env: _Names, what: str) -> Any:
    if isinstance(node, ast.Expression):
        return _walk(node.body, env, what)
    if isinstance(node, ast.Constant):
        if type(node.value) in (int, float):
            return float(node.value)
        raise TextValueError(f"{what}: {node.value!r} is not a number")
    if isinstance(node, ast.Name):
        return env.lookup(node.id, what)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _scalar(_walk(node.operand, env, what), what)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
        a = _scalar(_walk(node.left, env, what), what)
        b = _scalar(_walk(node.right, env, what), what)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            if isinstance(b, float) and b == 0.0:
                raise TextValueError(f"{what}: division by zero")
            return a / b
        return _power(a, b, what)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            callee = repr(node.func.id) if isinstance(node.func, ast.Name) else "a computed function"
            raise TextValueError(f"{what}: calling {callee} is not allowed (only {', '.join(FUNCTIONS)})")
        if node.keywords:
            raise TextValueError(f"{what}: {node.func.id} takes its arguments by position")
        return _call(node.func.id, [_scalar(_walk(a, env, what), what) for a in node.args], what)
    kind = _KIND.get(type(node), type(node).__name__)
    raise TextValueError(f"{what}: {kind} is not allowed (only numbers, names, + - * / ^, parentheses and "
                         f"{', '.join(FUNCTIONS)})")


def _entry(text: str, env: _Names, what: str) -> Any:
    src = text.replace("^", "**")
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as err:
        raise TextValueError(f"{what}: {text!r} is not an expression ({err.msg})") from None
    return _walk(tree, env, what)


def _caller(depth: int):
    try:
        return sys._getframe(depth + 1)
    except ValueError:
        return None


def expr(text: str, names: Optional[Mapping[str, Any]] = None, *, _depth: int = 1) -> Any:
    """``text`` as one expression: a float where it is numbers alone, else a Signal (a vector Signal where it
    is that name alone). ``names`` first, then the caller's variables, then ``t`` and ``pi``."""
    env = _Names(names, _caller(_depth))
    return _entry(text.strip(), env, f"expression {text.strip()!r}")


# ---- arrays -------------------------------------------------------------------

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

    def level(path: str) -> List[Any]:
        """Items up to the matching ']' (or the end, at the top): all arrays or all entries."""
        nonlocal pos
        items: List[Any] = []
        kinds = set()
        while pos < len(toks):
            tok = toks[pos]
            if tok == "]":
                return items
            pos += 1
            if tok == "[":
                sub = level(f"{path}[{len(items)}]")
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

    value = level("")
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


__all__ = ["expr", "arr", "TextValueError", "FUNCTIONS"]
