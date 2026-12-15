"""RCTM Q3 / W3: is the speedup stable across independent sessions, with and without CUDA Graphs?

Runs every arm once per session, in a freshly shuffled order per session, each arm in its own
subprocess with its own compile cache (same protocol as tools/open_items.py `whole`). The speedup of
an arm is taken against the FP16 Eager of the SAME session; across sessions we report median and IQR.

  python rebuttal/RCTM/r1_sessions.py                      # 5 sessions, 256 + 512
  python rebuttal/RCTM/r1_sessions.py --sessions 5 --sizes 256 512 1024
  python rebuttal/RCTM/r1_sessions.py --summarize optimization_results/YYYYMMDD-HHMM

Output: optimization_results/YYYYMMDD-HHMM/  (s<k>_<arm>/ run folders, rctm_r1/ audit + summary.csv)
"""
import argparse
import csv
import datetime
import json
import os
import pathlib
import random
import statistics
import subprocess
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location

ROOT = pathlib.Path(__file__).resolve().parents[2]
os.chdir(ROOT)
_spec = spec_from_file_location("_rctm_open_items", ROOT / "tools/open_items.py")
oi = module_from_spec(_spec)
_spec.loader.exec_module(oi)

AD = "rebuttal/RCTM/adapters.py:"
TM = "optimizations/teammate_reproduction.py:"
ARMS = {
    "eager":     ["--backend", "eager"],
    "eager_cg":  ["--backend", "custom", "--adapter", AD + "build_eager_cudagraph"],
    "final":     ["--backend", "custom", "--adapter", "optimizations/full_system.py:build_best_qkfold"],   # Exp E
    "final_cg":  ["--backend", "custom", "--adapter", AD + "build_final_cudagraph"],
    "manual":    ["--backend", "custom", "--adapter", TM + "build_full"],                  # earlier manual variant (M1-M5)
    "manual_cg": ["--backend", "custom", "--adapter", TM + "build_full_reduce_overhead"],  # same + CUDA Graphs (Table 6, 3.34x)
}
# Each arm is compared with the Eager of the same graph setting and with plain Eager.
AUDIT = "rctm_r1"
PAIRS = {"eager_cg": "eager", "final": "eager", "final_cg": "eager_cg", "manual": "eager", "manual_cg": "eager_cg"}


def iqr(xs):
    xs = sorted(xs)
    if len(xs) < 2:
        return xs[0], xs[0]
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return q[0], q[2]


def run(args):
    oi.gpu_idle_or_die(args.force)
    group = oi.new_group()
    audit = group / AUDIT
    audit.mkdir()
    subprocess.run("git rev-parse HEAD; git status --short", shell=True, stdout=open(audit / "git.txt", "w"))
    subprocess.run("sha256sum optimizations/*.py optimizations/gdfn_rows_configs/*.json rebuttal/RCTM/*.py",
                   shell=True, stdout=open(audit / "sources.sha256", "w"))
    subprocess.run([sys.executable, "scripts/verify_reference.py"], check=True)
    smi = subprocess.Popen(["nvidia-smi", "-i", oi.gpu_index(), "--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,"
                            "temperature.gpu,utilization.gpu,clocks_throttle_reasons.active", "--format=csv", "-lms", "200"],
                           stdout=open(audit / "gpu_clock.csv", "w"))
    common = ["--precision", "fp16", "--compile-mode", "default", "--sizes", *map(str, args.sizes),
              "--warmup", "5", "--iters", "20", "--repeats", "2", "--timing-images", "2",
              "--seed", "2026", "--timing-details"]
    rng = random.Random(args.seed)
    plan = []
    for k in range(1, args.sessions + 1):
        order = list(args.arms)
        if getattr(args, "fwdrev", False):      # deterministic forward / reverse orders (open_items protocol)
            order = order if k % 2 else order[::-1]
        else:
            rng.shuffle(order)
        plan.append(order)
    (audit / "plan.json").write_text(json.dumps({"sizes": args.sizes, "seed": args.seed, "sessions": plan}, indent=1))
    print("GROUP =", group)
    t0 = time.time()
    try:
        for k, order in enumerate(plan, 1):
            print(f"\n##### session {k}/{len(plan)}: {' -> '.join(order)}", flush=True)
            for arm in order:
                name = f"s{k}_{arm}"
                cache = audit / f"{name}_cache"
                for d in ("inductor", "triton", "cuda"):
                    (cache / d).mkdir(parents=True)
                env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                           TORCHINDUCTOR_CACHE_DIR=str((cache / "inductor").resolve()),
                           TRITON_CACHE_DIR=str((cache / "triton").resolve()),
                           CUDA_CACHE_PATH=str((cache / "cuda").resolve()))
                print(f"=== {name} ({time.time() - t0:.0f}s)", flush=True)
                oi.run_env([sys.executable, "scripts/run_experiment.py", "--name", name, *common, *ARMS[arm],
                            "--group-root", str(group)], env, audit / f"{name}.log")
    finally:
        smi.terminate()
    summarize(group)


def summarize(group):
    group = pathlib.Path(group)
    plan = json.loads((group / AUDIT / "plan.json").read_text())
    ms = {}   # (arm, size) -> [ms per session]
    for k, order in enumerate(plan["sessions"], 1):
        for arm in order:
            for size in plan["sizes"]:
                f = group / f"s{k}_{arm}" / f"gopro_{size}" / "summary.json"
                if f.is_file():
                    ms.setdefault((arm, size), {})[k] = json.loads(f.read_text())["image_median_gpu_ms"]
    rows = []
    for size in plan["sizes"]:
        for arm in sorted({a for a, s in ms if s == size}, key=list(ARMS).index):
            t = ms[(arm, size)]
            row = {"size": size, "arm": arm, "sessions": len(t), "ms_median": statistics.median(t.values())}
            row["ms_q1"], row["ms_q3"] = iqr(list(t.values()))
            for label, ref in (("vs_eager", "eager"), ("vs_paired", PAIRS.get(arm))):
                r = ms.get((ref, size), {}) if ref else {}
                sp = [r[k] / t[k] for k in t if k in r]
                if sp:
                    row[f"{label}_median"] = statistics.median(sp)
                    row[f"{label}_q1"], row[f"{label}_q3"] = iqr(sp)
            rows.append(row)
    fields = ["size", "arm", "sessions", "ms_median", "ms_q1", "ms_q3", "vs_eager_median", "vs_eager_q1", "vs_eager_q3",
              "vs_paired_median", "vs_paired_q1", "vs_paired_q3"]
    with open(group / AUDIT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{group}  (speedup = same-session ratio; median [IQR] over sessions)")
    print(f"{'size':>5} {'arm':<10} {'n':>2} {'GPU ms':>18} {'vs eager':>22} {'vs paired eager':>22}")
    f = lambda r, p: f"{r[p + '_median']:.3f} [{r[p + '_q1']:.3f}-{r[p + '_q3']:.3f}]" if p + "_median" in r else "-"
    for r in rows:
        print(f"{r['size']:>5} {r['arm']:<10} {r['sessions']:>2} {r['ms_median']:7.2f} [{r['ms_q1']:.2f}-{r['ms_q3']:.2f}] "
              f"{f(r, 'vs_eager'):>22} {f(r, 'vs_paired'):>22}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=5)
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true", help="run even if the GPU is busy (results not comparable)")
    ap.add_argument("--summarize", metavar="GROUP", help="only rebuild summary.csv for a finished group")
    a = ap.parse_args()
    summarize(a.summarize) if a.summarize else run(a)
