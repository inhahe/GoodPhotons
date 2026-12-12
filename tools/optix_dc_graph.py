"""The direct-call graph of the OptiX render build (GPU-RT-CORES; design.md, *The OptiX render build*), from its
PTX: which direct callables each program can call, through the functions it holds.

    python tools/optix_dc_graph.py <optix_render_dev.ptx> [--header <out.h>] [--labels src/optix_render_dc.h]
                                   [--list FT_OT_DC_LIST_BACKWARD]

A direct call is `call (...), _optix_call_direct_callable, (%rN)` after `mov.u32 %rN, <index>`; a program is the
raygen or a `__direct_callable__<label>` function, and what it holds is every function it calls but another
program, transitively. Prints each program's callees, and with --header writes them as a C++ table
(FT_OT_DC_CALLS, read by optix_render.cpp to size the pipeline's stack by the deepest chain of frames).
Fails where a function the programs call out of line reads the launch index and makes no OptiX call
(launch_index_readers), which OptiX's link would refuse only when a render first loads the programs.
`--list` names the family's list in the labels file (optix_render_dc.h holds one list per family of programs), the one
the PTX was compiled with (FT_OT_FAMILY).
"""
import argparse
import os
import re
import sys


def parse(ptx):
    heads = list(re.finditer(r"^(?:\.visible |\.weak )?\.(func|entry)\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_$]*)",
                             ptx, re.M))
    funcs = {}
    for k, m in enumerate(heads):
        end = heads[k + 1].start() if k + 1 < len(heads) else len(ptx)
        body = ptx[m.end():end]
        if "{" in body:
            funcs[m.group(2)] = body
    calls, dcs = {}, {}
    for name, body in funcs.items():
        cs = set(re.findall(r"call(?:\.uni)?\s+(?:\([^)]*\),\s*)?([A-Za-z_][A-Za-z0-9_$]*)", body))
        calls[name] = {c for c in cs if c in funcs}
        ids = set()
        for m in re.finditer(r"call \([^)]*\), _optix_call_direct_callable,\s*\((%r\d+)\);", body):
            reg = m.group(1)
            # Every constant the register is given anywhere in the function: the optimiser may merge two calls
            # into one whose index each predecessor block sets, so the textually last is not enough. A register
            # set from anything but a constant leaves the index unknown, which is refused.
            movs = re.findall(r"mov\.u32\s+" + re.escape(reg) + r",\s*([^;]+);", body)
            if not movs or any(not v.strip().isdigit() for v in movs):
                raise SystemExit("a direct call through %s in %s whose index is no constant" % (reg, name))
            ids.update(int(v) for v in movs)
        dcs[name] = ids
    return funcs, calls, dcs


def launch_index_readers(funcs, calls, programs):
    """The functions a program -- a direct callable or a raygen -- calls out of line (itself or through functions
    it calls so) that read the launch index (`%tid`: the launch index's record, dOtThread, the path's time among
    it) and make no OptiX call:
    OptiX copies such a function into each program that calls it, and the module then fails to link, an unresolved
    copy of it in each (render_cuda_dev.cuh, FT_OT_INLINE). A function that makes an OptiX call OptiX inlines
    itself; one only the intersection programs reach links (the movers' tests, dOtIntersectMover)."""
    # An OptiX call is inline assembly from OptiX's headers, written `call(%r1, ...), _optix_...` without a space,
    # where nvcc's own are `call.uni (...), name`.
    optix = {n for n, b in funcs.items() if re.search(r"call(?:\.uni)?\s*(?:\([^)]*\),\s*)?_optix_", b)}
    changed = True
    while changed:
        changed = False
        for n in funcs:
            if n not in optix and calls[n] & optix:
                optix.add(n)
                changed = True
    reached, todo = set(), [c for p in programs for c in calls[p]]
    while todo:
        f = todo.pop()
        if f in reached or f in programs:
            continue
        reached.add(f)
        todo += list(calls[f])
    return sorted(n for n in reached if "%tid" in funcs[n] and n not in optix)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ptx")
    ap.add_argument("--header")
    ap.add_argument("--labels", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                     "src", "optix_render_dc.h"))
    ap.add_argument("--list", default="FT_OT_DC_LIST_BACKWARD")
    a = ap.parse_args()
    ptx = open(a.ptx, encoding="utf-8", errors="replace").read()
    # The list's text: from its #define's (X) through the last line that continues it -- on that line or the ones
    # after -- and its entries, X(label, ...), wherever they sit.
    src = open(a.labels, encoding="utf-8").read()
    m = re.search(r"^#define " + re.escape(a.list) + r"\(X\)((?:[^\n]*\\\n)*[^\n]*)", src, re.M)
    if not m:
        raise SystemExit("no #define %s(X) in %s" % (a.list, a.labels))
    labels = re.findall(r"\bX\((\w+),", m.group(1))
    if not labels:
        raise SystemExit("#define %s(X) in %s lists no X(label, ...) entry" % (a.list, a.labels))
    funcs, calls, dcs = parse(ptx)
    programs = {n for n in funcs if n.startswith("__direct_callable__") or n.startswith("__raygen__")}

    def reach(name):
        seen, todo, ids = set(), [name], set()
        while todo:
            f = todo.pop()
            if f in seen:
                continue
            seen.add(f)
            ids |= dcs[f]
            todo += [c for c in calls[f] if c not in programs]
        return ids

    table = {}
    for p in sorted(programs):
        ids = sorted(reach(p))
        bad = [i for i in ids if i >= len(labels)]
        if bad:
            raise SystemExit("%s calls direct callable %s, past the %d optix_render_dc.h lists" % (p, bad, len(labels)))
        table[p] = ids
        print("%-40s -> %s" % (p, ", ".join(labels[i] for i in ids) or "-"))
    # Every listed callable must be a program here, and the graph acyclic.
    for lab in labels:
        if "__direct_callable__" + lab not in table:
            raise SystemExit("no program __direct_callable__%s in the PTX" % lab)

    def depth(i, stack=()):
        if i in stack:
            raise SystemExit("a cycle of direct calls: " + " -> ".join(labels[j] for j in stack + (i,)))
        return 1 + max([depth(j, stack + (i,)) for j in table["__direct_callable__" + labels[i]]] or [0])

    for p in sorted(n for n in table if n.startswith("__raygen__")):
        print("deepest chain of direct calls from %s: %d" % (p, max([depth(i) for i in table[p]] or [0])))
    bad = launch_index_readers(funcs, calls, programs)
    if bad:
        raise SystemExit("functions the programs call out of line read the launch index and make no OptiX call, which "
                         "OptiX cannot link (inline them in the OptiX build: FT_OT_INLINE):" + "".join(
                             chr(10) + "  " + n for n in bad))
    if a.header:
        lines = ["// Generated by tools/optix_dc_graph.py from the OptiX render build's PTX: do not edit.",
                 "// The direct callables each direct callable calls (%s's order), and the raygens'." % a.list,
                 "#pragma once", ""]
        for lab in labels:
            ids = table["__direct_callable__" + lab]
            lines.append("#define FT_OT_DC_CALLS_%s {%s}" % (lab, ", ".join(map(str, ids)) or "-1"))
        for p in sorted(n for n in table if n.startswith("__raygen__")):
            lines.append("#define FT_OT_RG_CALLS_%s {%s}" % (p[len("__raygen__"):], ", ".join(map(str, table[p])) or "-1"))
            lines.append("#define FT_OT_RG_DEPTH_%s %d" % (p[len("__raygen__"):],
                                                         max([depth(i) for i in table[p]] or [0])))
        open(a.header, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
