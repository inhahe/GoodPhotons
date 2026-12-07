"""The size OptiX's forced inlining gives the programs of a module (GPU-RT-CORES; design.md, *The OptiX render
build*): OptiX compiles every function that reaches an OptiX call (_optix_*) into each of its call sites,
recursively, so a function's compiled size is its own and its reaching callees', again at every call.

    python tools/optix_inline_size.py <module.ptx> [<name substring> ...]

With names, the functions whose (mangled) names hold one are taken as direct callables -- programs of their
own, which no caller inlines -- and the programs' total and largest are printed, with every reaching
function's own size, call sites and inlined size. The PTX: nvcc -ptx -rdc=true on the unit, with the flags
CMakeLists.txt gives its OptiX-IR."""
import re
import sys
from collections import defaultdict

ptx = open(sys.argv[1], encoding="utf-8", errors="replace").read()
# Function bodies: '.func' or '.entry' header ... '{' ... matching '}' at column 0.
heads = list(re.finditer(r"^(?:\.visible |\.weak )?\.(func|entry)\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_$]*)", ptx, re.M))
funcs = {}
for k, m in enumerate(heads):
    name = m.group(2)
    start = m.end()
    end = heads[k + 1].start() if k + 1 < len(heads) else len(ptx)
    body = ptx[start:end]
    if "{" not in body:
        continue   # a declaration
    funcs[name] = body
size = {n: b.count("\n") for n, b in funcs.items()}
calls = {}
optix = {}
for n, b in funcs.items():
    cs = re.findall(r"call(?:\.uni)?\s+(?:\([^)]*\),\s*)?([A-Za-z_][A-Za-z0-9_$]*)", b)
    optix[n] = any(c.startswith("_optix_") for c in cs)
    calls[n] = [c for c in cs if c in funcs]
reach = {}


def reaches(n, seen=()):
    if n in reach:
        return reach[n]
    if n in seen:
        return False
    r = optix[n] or any(reaches(c, seen + (n,)) for c in calls[n])
    reach[n] = r
    return r


for n in funcs:
    reaches(n)
memo = {}


def inlined(n, depth=0):
    if n in memo:
        return memo[n]
    if depth > 60:
        return float("inf")
    tot = size[n]
    for c in calls[n]:
        if reach.get(c):
            tot += inlined(c, depth + 1)
    memo[n] = tot
    return tot


entries = [m.group(2) for m in heads if m.group(1) == "entry"]
print("functions", len(funcs), "reaching an OptiX call", sum(1 for n in funcs if reach[n]))
for e in entries:
    print("entry", e, "own", size[e], "lines; inlined", inlined(e))
top = sorted(((inlined(n), n) for n in funcs if reach[n]), reverse=True)[:12]
for v, n in top:
    print(f"{v:14,.0f}  own {size[n]:7d}  calls {len(calls[n]):4d}  {n[:110]}")

# With the named functions behind direct callables (argv[2:], substrings of their names): each is its own
# program, so no caller inlines it; the total is the sum of every program's inlined size.
if len(sys.argv) > 2:
    pats = sys.argv[2:]
    dc = {n for n in funcs if reach[n] and any(p in n for p in pats)}
    memo2 = {}

    def inl(n, top):
        key = (n, top)
        if key in memo2:
            return memo2[key]
        tot = size[n]
        for c in calls[n]:
            if reach.get(c) and c not in dc:
                tot += inl(c, False)
        memo2[key] = tot
        return tot

    progs = entries + sorted(dc)
    total = 0
    for p in progs:
        v = inl(p, True)
        total += v
    print("direct callables", len(dc), "programs' total", f"{total:,}", "largest", f"{max(inl(p, True) for p in progs):,}")
    for p in sorted(progs, key=lambda p: -inl(p, True))[:8]:
        print(f"  {inl(p, True):12,}  {p[:100]}")

# Every function reaching an OptiX call: its own size, its call sites in such functions, its inlined size.
if len(sys.argv) > 2:
    sites = defaultdict(int)
    for n in funcs:
        if reach[n]:
            for c in calls[n]:
                if reach.get(c):
                    sites[c] += 1
    print("--- reaching functions: own, call sites, inlined (with the direct callables above as boundaries)")
    for n in sorted((n for n in funcs if reach[n]), key=lambda n: -inl(n, True)):
        short = re.sub(r"_ZN\d+_INTERNAL_[0-9a-f]+_\d+_[a-z_]+_cu_[0-9a-f]+", "", n)
        print(f"  {size[n]:7d} {sites[n]:4d} {inl(n, True):10,}  {'DC ' if n in dc else '   '}{short[:90]}")
