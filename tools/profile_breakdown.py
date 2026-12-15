"""Per-category GPU kernel time from the torch.profiler traces written by `open_items.py profile`.

  python tools/profile_breakdown.py optimization_results/20261123-0652
  python tools/profile_breakdown.py optimization_results/20261123-0652 --arms pf_b_rows pf_b_mdta
  python tools/profile_breakdown.py optimization_results/20261123-0652 --detail "1x1 conv" --sizes 512

--detail CATEGORY lists, per arm, the kernels in that category (kernel name, ATen op, input shapes)
with ms per forward, to see which kernels changed between arms.

Reads <group>/<arm>/profile_torch_<size>/{trace.json,profile_meta.json} (read-only) and prints, per
size, ms per forward for each kernel category, one column per arm. The categories and the
busy-time computation are the ones `colab/b_steps.py prof` used for the HANDOFF-1 A-vs-B table
(taken from that file's source, not re-implemented), so the numbers are comparable with it.
Profiler timings are inflated relative to uninstrumented runs: compare arms, not absolute ms.
Writes category_breakdown.csv and busy_summary.json to a fresh optimization_results/<ts>/pf_breakdown/.
CPU only; no GPU needed.
"""
import argparse
import ast
import csv
import datetime
import json
import pathlib
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_b_steps_helpers():
    # b_steps.py runs its steps at import time, so only these definitions are taken from its source.
    src = (ROOT / "colab" / "b_steps.py").read_text()
    wanted = {"CONV_OPS", "MDTA_DW", "classify", "trace_summary"}
    keep = [n for n in ast.parse(src).body
            if (isinstance(n, ast.FunctionDef) and n.name in wanted)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in wanted for t in n.targets))]
    ns = {"json": json}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "colab/b_steps.py", "exec"), ns)
    missing = wanted - set(ns)
    if missing:
        raise SystemExit(f"colab/b_steps.py no longer defines {sorted(missing)}")
    return ns


def detail(classify, a, group):
    for size in a.sizes:
        for arm in a.arms:
            folder = group / arm / f"profile_torch_{size}"
            if not (folder / "trace.json").exists():
                print(f"missing: {folder}")
                continue
            steps = json.loads((folder / "profile_meta.json").read_text())["profiled_steps"]
            ev = json.loads((folder / "trace.json").read_text())
            ev = ev["traceEvents"] if isinstance(ev, dict) else ev
            ops = {e["args"]["External id"]: (e["name"], e["args"].get("Input Dims") or [])
                   for e in ev if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
            acc = {}
            for e in ev:
                if e.get("cat", "").lower() in ("kernel", "gpu_memset", "gpu_memcpy") and e.get("ph") == "X":
                    op, dims = ops.get(e.get("args", {}).get("External id"), (None, []))
                    if classify(e["name"], op, dims) != a.detail:
                        continue
                    key = (e["name"][:60], op or "-", str([d for d in dims if d])[:70])
                    n, ms = acc.get(key, (0, 0.0))
                    acc[key] = (n + 1, ms + e["dur"] / 1000.0 / steps)
            total = sum(ms for _, ms in acc.values())
            print(f"\n--- {size}² {arm}: '{a.detail}' {total:.2f} ms/forward, {len(acc)} distinct kernels ---")
            print(f"{'ms/fwd':>8} {'calls/fwd':>9}  kernel | op | input dims")
            for (k, op, dims), (n, ms) in sorted(acc.items(), key=lambda kv: -kv[1][1])[:a.top]:
                print(f"{ms:8.2f} {n / steps:9.1f}  {k} | {op} | {dims}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=pathlib.Path)
    ap.add_argument("--arms", nargs="+", default=["pf_b_rows", "pf_b_mdta", "pf_b_mdta_qkfold_resfuse"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[256, 512])
    ap.add_argument("--detail", metavar="CATEGORY", help='list the kernels of one category, e.g. "MDTA BMM"')
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    helpers = load_b_steps_helpers()
    trace_summary = helpers["trace_summary"]
    group = a.group if a.group.is_absolute() else ROOT / a.group

    if a.detail:
        detail(helpers["classify"], a, a.group if a.group.is_absolute() else ROOT / a.group)
        return
    res = {}
    for arm in a.arms:
        for size in a.sizes:
            folder = group / arm / f"profile_torch_{size}"
            if (folder / "trace.json").exists():
                res[(arm, size)] = trace_summary(folder)
            else:
                print(f"missing: {folder.relative_to(ROOT)}")
    arms = [x for x in a.arms if any((x, s) in res for s in a.sizes)]
    if not arms:
        raise SystemExit("no traces found")

    w = max(12, *(len(x) for x in arms))
    print(f"\nsource: {group.relative_to(ROOT)} (torch.profiler; inflated vs. uninstrumented, compare arms only)")
    print("\nGPU busy (kernel ms / forward, timeline ms / forward, busy fraction)")
    for size in a.sizes:
        for arm in arms:
            s = res.get((arm, size))
            if s:
                print(f"  {size:>5}  {arm:<{w}}  {s['busy_ms']:9.2f}  {s['window_ms']:9.2f}  {100 * s['busy_frac']:5.1f}%")

    rows = []
    for size in a.sizes:
        got = [x for x in arms if (x, size) in res]
        if not got:
            continue
        cats = {}
        for x in got:
            for c, v in res[(x, size)]["cat_ms"].items():
                cats.setdefault(c, {})[x] = v
        ref = got[0]
        print(f"\n--- {size}²: GPU kernel time per forward (ms) ---")
        print(f"{'category':38} " + " ".join(f"{x:>{w}}" for x in got) + f"  {'Δ vs ' + ref:>{w + 5}}")
        for c in sorted(cats, key=lambda c: -cats[c].get(got[-1], 0)):
            vals = [cats[c].get(x, 0.0) for x in got]
            delta = "  ".join(f"{v - vals[0]:+8.2f}" for v in vals[1:])
            print(f"{c:38} " + " ".join(f"{v:{w}.2f}" for v in vals) + f"  {delta}")
            rows.append(dict(size=size, category=c, **{f"{x}_ms_per_fwd": round(cats[c].get(x, 0.0), 4) for x in got}))
        tots = [sum(res[(x, size)]["cat_ms"].values()) for x in got]
        print(f"{'TOTAL':38} " + " ".join(f"{v:{w}.2f}" for v in tots)
              + "  " + "  ".join(f"{v - tots[0]:+8.2f}" for v in tots[1:]))

    while True:
        out = ROOT / "optimization_results" / datetime.datetime.now().strftime("%Y%m%d-%H%M") / "pf_breakdown"
        try:
            out.mkdir(parents=True)
            break
        except FileExistsError:
            time.sleep(20)
    fields = ["size", "category"] + [f"{x}_ms_per_fwd" for x in arms]
    with open(out / "category_breakdown.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, restval="")
        wr.writeheader()
        wr.writerows(rows)
    (out / "busy_summary.json").write_text(json.dumps(
        {"source_group": str(group.relative_to(ROOT)),
         **{f"{arm}_{size}": {k: v for k, v in s.items() if k != "cat_ms"} for (arm, size), s in res.items()}},
        indent=1) + "\n")
    print(f"\nsaved {out.relative_to(ROOT)}/category_breakdown.csv and busy_summary.json")


if __name__ == "__main__":
    main()
