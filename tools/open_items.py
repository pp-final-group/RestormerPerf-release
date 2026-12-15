"""HANDOFF-1 §6 open items on the local GPU.

Run from the repo root inside the project venv, with CUDA_VISIBLE_DEVICES set to an idle GPU.
Needs optimization_reference/ and the GPU's B tile table (python colab/b_steps.py b2 b3).

  python tools/open_items.py check            # GPU correctness: B-loop == B bitwise, MDTA vs official (~2 min)
  python tools/open_items.py bw               # item 3/4 microbench: B vs B-loop vs streaming floor (~5 min)
  python tools/open_items.py whole            # whole model, 6 arms x 3 sizes + clock log (~1.5 h)
  python tools/open_items.py whole --reverse  # same, reverse arm order
  python tools/open_items.py summary          # table from the latest `whole` group(s)
  python tools/open_items.py whole --set ablation [--reverse]   # teammate leftovers: Hybrid, M3/M4/M5, CUDA Graphs
  python tools/open_items.py summary --set ablation
  python tools/open_items.py whole --set baseline [--reverse]   # baton-1 claims: plain Inductor, Hybrid, M1, full bundle
  python tools/open_items.py profile          # torch.profiler at 256/512 for 7 arms (kernel breakdown)
  python tools/open_items.py whole --set extra [--reverse]   # 1x1-as-linear, residual fusion, Q/K-norm folding

Every run writes a fresh optimization_results/YYYYMMDD-HHMM/<name>/ folder and never touches
existing results or optimization_reference/.
"""
import argparse
import csv
import datetime
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location

ROOT = pathlib.Path(__file__).resolve().parents[1]
os.chdir(ROOT)
ARM_SETS = {}
ARMS = [
    ("oi_eager", ["--backend", "eager"]),
    ("oi_b_rows", ["--backend", "custom", "--adapter", "optimizations/gdfn_dwgate_rows.py:build_rows"]),
    ("oi_b_loop", ["--backend", "custom", "--adapter", "optimizations/gdfn_dwgate_rows_loop.py:build_rows_loop"]),
    ("oi_mdta_only", ["--backend", "custom", "--adapter", "optimizations/mdta_blockdiag.py:build_mdta_only"]),
    ("oi_b_mdta", ["--backend", "custom", "--adapter", "optimizations/mdta_blockdiag.py:build_rows_mdta"]),
    ("oi_bloop_mdta", ["--backend", "custom", "--adapter", "optimizations/mdta_blockdiag.py:build_rows_loop_mdta"]),
]
_ABL = "optimizations/b_ablation.py:"
ARM_SETS["open"] = ARMS
ARM_SETS["ablation"] = [   # teammate leftovers: Hybrid alone (missing 256/1024 cells), M3/M4/M5 alone, CUDA Graphs
    ("ab_eager", ["--backend", "eager"]),
    ("ab_b_rows", ["--backend", "custom", "--adapter", "optimizations/gdfn_dwgate_rows.py:build_rows"]),
    ("ab_b_m3", ["--backend", "custom", "--adapter", _ABL + "build_rows_m3"]),
    ("ab_b_m4", ["--backend", "custom", "--adapter", _ABL + "build_rows_m4"]),
    ("ab_b_m5", ["--backend", "custom", "--adapter", _ABL + "build_rows_m5"]),
    ("ab_b_m345", ["--backend", "custom", "--adapter", _ABL + "build_rows_m345"]),
    ("ab_b_m6", ["--backend", "custom", "--adapter", _ABL + "build_rows_m6"]),
    ("ab_b_m7", ["--backend", "custom", "--adapter", _ABL + "build_rows_m7"]),
    ("ab_b_cudagraph", ["--backend", "custom", "--adapter", _ABL + "build_rows_cudagraph"]),
]
_TM = "optimizations/teammate_reproduction.py:"
ARM_SETS["baseline"] = [   # baton-1 claims on this GPU: plain Inductor regression, Hybrid, M1, full M1-M5 bundle
    ("bl_eager", ["--backend", "eager"]),
    ("bl_inductor", ["--backend", "inductor"]),
    ("bl_hybrid", ["--backend", "custom", "--adapter", _TM + "build_hybrid"]),
    ("bl_hybrid_m1", ["--backend", "custom", "--adapter", _TM + "build_hybrid_m1"]),
    ("bl_full_default", ["--backend", "custom", "--adapter", _TM + "build_full"]),
    ("bl_full_reduce_overhead", ["--backend", "custom", "--adapter", _TM + "build_full_reduce_overhead"]),
]
_EX = "optimizations/b_extra.py:"
ARM_SETS["extra"] = [   # follow-ups on the remaining hotspots (1x1 conv, residual add, Q/K normalize)
    ("ex_eager", ["--backend", "eager"]),
    ("ex_b_rows", ["--backend", "custom", "--adapter", "optimizations/gdfn_dwgate_rows.py:build_rows"]),
    ("ex_b_mdta", ["--backend", "custom", "--adapter", "optimizations/mdta_blockdiag.py:build_rows_mdta"]),
    ("ex_b_linear1x1", ["--backend", "custom", "--adapter", _EX + "build_rows_linear1x1"]),
    ("ex_b_resfuse", ["--backend", "custom", "--adapter", _EX + "build_rows_resfuse"]),
    ("ex_b_mdta_resfuse", ["--backend", "custom", "--adapter", _EX + "build_rows_mdta_resfuse"]),
    ("ex_b_mdta_qkfold", ["--backend", "custom", "--adapter", _EX + "build_rows_mdta_qkfold"]),
    ("ex_b_mdta_qkfold_resfuse", ["--backend", "custom", "--adapter", _EX + "build_rows_mdta_qkfold_resfuse"]),
]
ARM_SETS["final"] = [   # headline table: every baton's final version and ours, in one paired batch
    ("fn_eager", ["--backend", "eager"]),
    ("fn_hybrid_m1", ["--backend", "custom", "--adapter", _TM + "build_hybrid_m1"]),               # baton 1 (T4 PDF) best
    ("fn_h0_final", ["--backend", "custom", "--adapter", "optimizations/gdfn_fusion_schedule.py:build_all"]),  # HANDOFF-0
    ("fn_b_rows", ["--backend", "custom", "--adapter", "optimizations/gdfn_dwgate_rows.py:build_rows"]),       # HANDOFF-1
    ("fn_bloop_mdta", ["--backend", "custom", "--adapter", "optimizations/mdta_blockdiag.py:build_rows_loop_mdta"]),  # HANDOFF-2
]
_DN = "optimizations/mdta_dwnorm.py:"
ARM_SETS["mdta2"] = [   # MDTA depthwise 3x3 + Q/K norms fused into one Triton kernel, on block-diagonal MDTA
    ("dn_eager", ["--backend", "eager"]),
    ("dn_b_rows", ["--backend", "custom", "--adapter", "optimizations/gdfn_dwgate_rows.py:build_rows"]),
    ("dn_bloop_mdta", ["--backend", "custom", "--adapter", "optimizations/mdta_blockdiag.py:build_rows_loop_mdta"]),
    ("dn_bloop_mdta_dwnorm", ["--backend", "custom", "--adapter", _DN + "build_rows_loop_mdta_dwnorm"]),
    ("dn_b_mdta_dwnorm", ["--backend", "custom", "--adapter", _DN + "build_rows_mdta_dwnorm"]),
]
_FS = "optimizations/full_system.py:"
ARM_SETS["full"] = [   # fully-enabled variants on top of HANDOFF-2's final version (B-loop + block-diagonal MDTA)
    ("fu_eager", ["--backend", "eager"]),
    ("fu_best", ["--backend", "custom", "--adapter", "optimizations/mdta_blockdiag.py:build_rows_loop_mdta"]),  # HANDOFF-2 final
    ("fu_best_resfuse", ["--backend", "custom", "--adapter", _FS + "build_best_resfuse"]),
    ("fu_best_qkfold_resfuse", ["--backend", "custom", "--adapter", _FS + "build_best_qkfold_resfuse"]),  # HANDOFF-2 Tier 2 recommendation
    ("fu_best_dwnorm", ["--backend", "custom", "--adapter", _DN + "build_rows_loop_mdta_dwnorm"]),
    ("fu_all", ["--backend", "custom", "--adapter", _FS + "build_all"]),                               # paper Methodology: all modules
]
ARM_SETS["main"] = [   # paper main table: each baton's final version and the decided final system, one batch
    ("mn_eager", ["--backend", "eager"]),
    ("mn_hybrid_m1", ["--backend", "custom", "--adapter", _TM + "build_hybrid_m1"]),
    ("mn_h0_final", ["--backend", "custom", "--adapter", "optimizations/gdfn_fusion_schedule.py:build_all"]),
    ("mn_b_rows", ["--backend", "custom", "--adapter", "optimizations/gdfn_dwgate_rows.py:build_rows"]),
    ("mn_bloop_mdta", ["--backend", "custom", "--adapter", "optimizations/mdta_blockdiag.py:build_rows_loop_mdta"]),
    ("mn_final", ["--backend", "custom", "--adapter", _FS + "build_best_qkfold"]),   # final system (HANDOFF-2)
]
ARM_SETS["qk"] = [   # 2x2 factorial on top of fu_best: qkfold x residual fusion (separates the two contributions)
    ("qk_eager", ["--backend", "eager"]),
    ("qk_best", ["--backend", "custom", "--adapter", "optimizations/mdta_blockdiag.py:build_rows_loop_mdta"]),
    ("qk_best_qkfold", ["--backend", "custom", "--adapter", _FS + "build_best_qkfold"]),
    ("qk_best_resfuse", ["--backend", "custom", "--adapter", _FS + "build_best_resfuse"]),
    ("qk_best_qkfold_resfuse", ["--backend", "custom", "--adapter", _FS + "build_best_qkfold_resfuse"]),
]
ARM_SETS["quick"] = [   # release quick check: FP16 Eager vs the final system only (same protocol as `main`)
    ("qs_eager", ["--backend", "eager"]),
    ("qs_final", ["--backend", "custom", "--adapter", _FS + "build_best_qkfold"]),
]
PROFILE_ARMS = [   # kernel-level breakdown (layout copies, 1x1, LayerNorm, MDTA, GDFN) at 256/512
    ("pf_eager", ["--backend", "eager"]),
    ("pf_inductor", ["--backend", "inductor"]),
    ("pf_hybrid", ["--backend", "custom", "--adapter", _TM + "build_hybrid"]),
    ("pf_hybrid_m1", ["--backend", "custom", "--adapter", _TM + "build_hybrid_m1"]),
    ("pf_b_rows", ["--backend", "custom", "--adapter", "optimizations/gdfn_dwgate_rows.py:build_rows"]),
    ("pf_b_mdta", ["--backend", "custom", "--adapter", "optimizations/mdta_blockdiag.py:build_rows_mdta"]),
    ("pf_b_mdta_qkfold_resfuse", ["--backend", "custom", "--adapter", _EX + "build_rows_mdta_qkfold_resfuse"]),
    ("pf_b_mdta_dwnorm", ["--backend", "custom", "--adapter", _DN + "build_rows_mdta_dwnorm"]),
    ("pf_bloop_mdta", ["--backend", "custom", "--adapter", "optimizations/mdta_blockdiag.py:build_rows_loop_mdta"]),
    ("pf_best_qkfold_resfuse", ["--backend", "custom", "--adapter", "optimizations/full_system.py:build_best_qkfold_resfuse"]),
    ("pf_all", ["--backend", "custom", "--adapter", "optimizations/full_system.py:build_all"]),
    ("pf_final", ["--backend", "custom", "--adapter", "optimizations/full_system.py:build_best_qkfold"]),   # final system
]
SIZES = ["256", "512", "1024"]
LAYOUT = lambda S: [(128, S, 4), (256, S // 2, 12), (256, S, 8), (512, S // 4, 12), (1024, S // 8, 8)]


def load(name, path):
    spec = spec_from_file_location(name, ROOT / path)
    mod = module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def new_group():
    while True:
        group = pathlib.Path("optimization_results") / datetime.datetime.now().strftime("%Y%m%d-%H%M")
        try:
            group.mkdir(parents=True)
            return group
        except FileExistsError:
            time.sleep(20)


def gpu_index():
    return os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]


def gpu_idle_or_die(force):
    q = subprocess.run(["nvidia-smi", "-i", gpu_index(), "--query-gpu=name,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout.strip()
    name, mem, util = [s.strip() for s in q.split(",")]
    print(f"GPU {gpu_index()}: {name}, {mem} MiB used, {util}% util")
    # Desktop / WSL2 machines keep ~2-3 GB of VRAM resident; the RTX 5060 Ti runs used 3500 here.
    max_idle_mem = int(os.environ.get("RESTORMER_IDLE_MAX_MEM_MIB", "1000"))
    if (int(mem) > max_idle_mem or int(util) > 10) and not force:
        raise SystemExit("GPU is busy (other jobs would distort timing). Wait until idle, or pass --force "
                         "(results then are NOT comparable and must be labelled as such).")


# ---------------------------------------------------------------- check
def step_check(args):
    import torch
    for test in ("tests/test_gdfn_dwgate_rows_loop.py", "tests/test_mdta_blockdiag.py", "tests/test_b_extra.py"):
        print("$ python", test, flush=True)
        subprocess.run([sys.executable, test], check=True)
    loop = load("_oi_loop", "optimizations/gdfn_dwgate_rows_loop.py")
    rows = loop.rows
    path, table = rows.load_table()
    print(f"tile table: {path} ({len(table)} shapes)")
    if not table:
        raise SystemExit("No tile table for this GPU: run `python colab/b_steps.py b2 b3` first.")
    bad = 0
    torch.manual_seed(0)
    with torch.no_grad():
        for S in (256, 512, 1024):
            for hidden, s, _ in LAYOUT(S):
                cfg = table.get((hidden, s, s), rows.DEFAULT_CONFIG)
                x = torch.randn(1, 2 * hidden, s, s, device="cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
                w = torch.randn(2 * hidden, 1, 3, 3, device="cuda", dtype=torch.float16)
                same = torch.equal(rows.dwgate_rows(x, w, cfg), loop.dwgate_rows_loop(x, w, cfg))
                bad += not same
                print(f"  hidden={hidden:4d} side={s:4d} cfg={cfg}: B-loop == B {same}")
    if bad:
        raise SystemExit(f"{bad} shapes differ -> do not run `whole`")
    # MDTA in FP16 on real level shapes vs official forward (not bitwise: GEMM order differs)
    arch = load("_oi_arch", "basicsr/models/archs/restormer_arch.py")
    mdta = load("_oi_mdta", "optimizations/mdta_blockdiag.py")
    with torch.no_grad():
        for dim, heads, side in ((48, 1, 512), (96, 2, 256), (192, 4, 128), (384, 8, 64)):
            a = arch.Attention(dim, heads, bias=False).cuda().half().eval()
            a.temperature.data = (torch.rand_like(a.temperature) * 2 + 0.5)
            x = torch.randn(1, dim, side, side, device="cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
            ref32 = a.float()(x.float())
            a.half()
            ref16 = a(x)
            new = mdta.BlockDiagMDTA(a)
            new16 = new(x)
            new.fold_qk_norm = True
            fold16 = new(x)
            e_ref = (ref16.float() - ref32).abs().max().item()
            e_new = (new16.float() - ref32).abs().max().item()
            e_fold = (fold16.float() - ref32).abs().max().item()
            print(f"  MDTA dim={dim} heads={heads} {side}²: |official16-fp32|={e_ref:.2e}  "
                  f"|blockdiag16-fp32|={e_new:.2e}  |qkfold16-fp32|={e_fold:.2e}")
    print("check OK")


# ---------------------------------------------------------------- bw (items 3/4)
def step_bw(args):
    import torch
    import triton
    loop = load("_oi_loop", "optimizations/gdfn_dwgate_rows_loop.py")
    rows = loop.rows
    _, table = rows.load_table()
    if not table:
        raise SystemExit("No tile table for this GPU: run `python colab/b_steps.py b2 b3` first.")
    group = new_group()
    out = group / "oi_gdfn_bw"
    out.mkdir()
    bench = lambda fn: triton.testing.do_bench(fn, warmup=25, rep=100, return_mode="median")
    rec = []
    torch.manual_seed(0)
    shapes = sorted({(h, s) for S in (256, 512, 1024) for h, s, _ in LAYOUT(S)})
    with torch.no_grad():
        for hidden, s in shapes:
            cfg = table.get((hidden, s, s), rows.DEFAULT_CONFIG)
            x = torch.randn(1, 2 * hidden, s, s, device="cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
            w = torch.randn(2 * hidden, 1, 3, 3, device="cuda", dtype=torch.float16)
            a = torch.randn(hidden * s * s, device="cuda", dtype=torch.float16)
            b = torch.randn_like(a)
            o = torch.empty_like(a)
            mb = 3 * hidden * s * s * 2 / 1e6          # read 2*hidden + write hidden, FP16
            t_b = bench(lambda: rows.dwgate_rows(x, w, cfg))
            t_l = bench(lambda: loop.dwgate_rows_loop(x, w, cfg))
            t_f = bench(lambda: torch.mul(a, b, out=o))  # same bytes, pure streaming: achievable floor
            rec.append(dict(hidden=hidden, side=s, cfg="x".join(map(str, cfg)), mb=mb, b_ms=t_b, loop_ms=t_l,
                            floor_ms=t_f, b_gbs=mb / t_b, floor_gbs=mb / t_f, b_over_floor=t_b / t_f, loop_over_b=t_l / t_b))
            print(f"hidden={hidden:4d} side={s:4d} {cfg}: B {t_b:7.3f}  B-loop {t_l:7.3f}  floor {t_f:7.3f} ms | "
                  f"B {mb / t_b:5.0f} GB/s, floor {mb / t_f:5.0f} GB/s, B/floor {t_b / t_f:4.2f}x, loop/B {t_l / t_b:4.2f}x", flush=True)
            del x, w, a, b, o
            torch.cuda.empty_cache()
    with open(out / "bw.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rec[0]))
        wr.writeheader()
        wr.writerows(rec)
    by = {(r["hidden"], r["side"]): r for r in rec}
    print("\nper-forward GDFN totals (ms):  B / B-loop / streaming floor")
    for S in (256, 512, 1024):
        tb = sum(n * by[(h, s)]["b_ms"] for h, s, n in LAYOUT(S))
        tl_ = sum(n * by[(h, s)]["loop_ms"] for h, s, n in LAYOUT(S))
        tf = sum(n * by[(h, s)]["floor_ms"] for h, s, n in LAYOUT(S))
        print(f"  {S:5d}²: {tb:8.2f} / {tl_:8.2f} / {tf:8.2f}   B/floor {tb / tf:.2f}x")
    (out / "env.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                                              "triton": triton.__version__}, indent=1))
    print("saved", out)


# ---------------------------------------------------------------- whole (items 1/3/5)
def run_env(cmd, env, log):
    print("$", " ".join(cmd), flush=True)
    with open(log, "w") as fh:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            fh.write(line)
            if not line.startswith(("  ", "{", "}")):
                print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"failed ({p.returncode}): {' '.join(cmd[:6])}; see {log}")


def step_whole(args):
    gpu_idle_or_die(args.force)
    group = new_group()
    audit = group / "oi_audit"
    audit.mkdir()
    subprocess.run("sha256sum optimizations/*.py optimizations/gdfn_rows_configs/*.json tools/open_items.py references/teammate/*.py",
                   shell=True, stdout=open(audit / "sources.sha256", "w"), check=True)
    subprocess.run("git rev-parse HEAD; git status --short", shell=True, stdout=open(audit / "git.txt", "w"))
    subprocess.run([sys.executable, "scripts/verify_reference.py"], check=True)
    smi = subprocess.Popen(["nvidia-smi", "-i", gpu_index(), "--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,"
                            "temperature.gpu,utilization.gpu,clocks_throttle_reasons.active", "--format=csv", "-lms", "100"],
                           stdout=open(audit / "gpu_clock.csv", "w"))
    common = ["--precision", "fp16", "--compile-mode", "default", "--sizes", *SIZES,
              "--warmup", "5", "--iters", "20", "--repeats", "2", "--timing-images", "2",
              "--seed", "2026", "--timing-details", "--save-predictions"]
    base = ARM_SETS[args.set]
    arms = base[::-1] if args.reverse else base
    windows = {}
    print("GROUP =", group, "| order:", " -> ".join(n for n, _ in arms))
    t0 = time.time()
    try:
        for name, backend in arms:
            cache = audit / f"{name}_cache"
            for d in ("inductor", "triton", "cuda"):
                (cache / d).mkdir(parents=True)
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                       TORCHINDUCTOR_CACHE_DIR=str((cache / "inductor").resolve()),
                       TRITON_CACHE_DIR=str((cache / "triton").resolve()),
                       CUDA_CACHE_PATH=str((cache / "cuda").resolve()))
            print(f"\n===== {name} ({time.time() - t0:.0f}s elapsed) =====", flush=True)
            start = datetime.datetime.now().isoformat(timespec="seconds")
            run_env([sys.executable, "scripts/run_experiment.py", "--name", name, *backend,
                     "--group-root", str(group), *common], env, audit / f"{name}.log")
            windows[name] = [start, datetime.datetime.now().isoformat(timespec="seconds")]
            (audit / "arm_windows.json").write_text(json.dumps({"order": [n for n, _ in arms], "windows": windows}, indent=1))
    finally:
        smi.terminate()
    run_env([sys.executable, "tools/baseline/backfill_fp32.py", "--out", str(group / f"{FID[args.set]}"),
             *[x for name, _ in base for x in ("--run", str(group / name))], "--sizes", *SIZES],
            os.environ.copy(), audit / "backfill.log")
    print(f"\ndone: {group} ({(time.time() - t0) / 60:.1f} min)")
    summarize(group, args.set)


# ---------------------------------------------------------------- profile (torch.profiler, separate from timing)
def step_profile(args):
    gpu_idle_or_die(args.force)
    group = new_group()
    audit = group / "pf_audit"
    audit.mkdir()
    common = ["--precision", "fp16", "--compile-mode", "default", "--sizes", "256", "512",
              "--warmup", "3", "--iters", "5", "--repeats", "1", "--timing-images", "1", "--seed", "2026",
              "--profile-torch", "--profile-sizes", "256", "512", "--profile-steps", "5"]
    for name, backend in [a for a in PROFILE_ARMS if not args.only or a[0] in args.only]:
        cache = audit / f"{name}_cache"
        for d in ("inductor", "triton", "cuda"):
            (cache / d).mkdir(parents=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                   TORCHINDUCTOR_CACHE_DIR=str((cache / "inductor").resolve()),
                   TRITON_CACHE_DIR=str((cache / "triton").resolve()),
                   CUDA_CACHE_PATH=str((cache / "cuda").resolve()))
        print(f"\n===== profile {name} =====", flush=True)
        run_env([sys.executable, "scripts/run_experiment.py", "--name", name, *backend,
                 "--group-root", str(group), *common], env, audit / f"{name}.log")
    print(f"\nprofiles in {group}/pf_*/**/profile_torch_*/ (ops_by_cuda_time.txt, trace.json)")


# ---------------------------------------------------------------- backfill (finish a `whole` group offline)
def step_backfill(args):
    """Re-run only the FP32 fidelity backfill + summary for a finished `whole` group (no GPU timing)."""
    group = pathlib.Path(args.group)
    base = ARM_SETS[args.set]
    missing = [name for name, _ in base if not (group / name).is_dir()]
    if missing:
        raise SystemExit(f"{group}: missing arms {missing}; this group did not finish timing")
    out = group / FID[args.set]
    if out.exists():
        raise SystemExit(f"{out} already exists")
    audit = next(p for p in (group / "oi_audit", group / "pf_audit") if p.is_dir())
    run_env([sys.executable, "tools/baseline/backfill_fp32.py", "--out", str(out),
             *[x for name, _ in base for x in ("--run", str(group / name))], "--sizes", *SIZES],
            os.environ.copy(), audit / "backfill_offline.log")
    summarize(group, args.set)


# ---------------------------------------------------------------- summary
def clock_stats(audit, windows):
    path = audit / "gpu_clock.csv"
    if not path.is_file():
        return {}
    rows = []
    for r in csv.reader(open(path)):
        if not r or r[0].startswith("timestamp"):
            continue
        try:
            ts = datetime.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f")
            rows.append((ts, float(r[1].split()[0]), float(r[3].split()[0]), r[6].strip()))
        except (ValueError, IndexError):
            continue
    out = {}
    for name, (a, b) in windows.items():
        a, b = datetime.datetime.fromisoformat(a), datetime.datetime.fromisoformat(b)
        sel = [x for x in rows if a <= x[0] <= b]
        if sel:
            out[name] = dict(sm_mhz_median=statistics.median(x[1] for x in sel),
                             sm_mhz_min=min(x[1] for x in sel), power_w_median=statistics.median(x[2] for x in sel),
                             throttled_frac=sum(x[3] not in ("0x0000000000000000", "0x0000000000000001") for x in sel) / len(sel))
    return out


FID = {"open": "oi_fidelity_audit", "ablation": "ab_fidelity_audit", "baseline": "bl_fidelity_audit",
       "extra": "ex_fidelity_audit", "final": "fn_fidelity_audit", "mdta2": "dn_fidelity_audit",
       "full": "fu_fidelity_audit", "qk": "qk_fidelity_audit",
       "main": "mn_fidelity_audit", "quick": "qs_fidelity_audit"}


def summarize(group, arm_set="open"):
    arms_list = ARM_SETS[arm_set]
    summ = group / FID[arm_set] / "summary.csv"
    rows = list(csv.DictReader(open(summ)))
    by = {(r["size"], r["variant"]): r for r in rows}
    print(f"\n{group}")
    print(f"{'size':>5} {'arm':<14} {'GPU med ms':>10} {'p95':>9} {'vs eager':>8} {'1st fwd s':>9} {'PSNR vs32':>9} {'dGT u8 dB':>10} {'alloc MiB':>9}")
    for size in SIZES:
        eager = float(by[(size, arms_list[0][0])]["image_median_gpu_ms"])
        for name, _ in arms_list:
            r = by.get((size, name))
            if not r:
                print(f"{size:>5} {name:<14} missing")
                continue
            ms = float(r["image_median_gpu_ms"])
            print(f"{size:>5} {name:<14} {ms:10.3f} {float(r['median_image_gpu_p95_ms']):9.3f} {eager / ms:7.3f}x "
                  f"{float(r['first_forward_and_compile_s'] or 'nan'):9.1f} {float(r['mean_psnr_vs_fp32_db'] or 'nan'):9.3f} "
                  f"{float(r['mean_delta_psnr_u8_db_vs_fp32'] or 'nan'):+10.5f} {float(r['max_peak_allocated_mib']):9.1f}")
    win = group / "oi_audit" / "arm_windows.json"
    if win.is_file():
        stats = clock_stats(group / "oi_audit", json.loads(win.read_text())["windows"])
        print("\nGPU clock / power during each arm (whole arm incl. compile; see gpu_clock.csv for detail)")
        for name, s in stats.items():
            print(f"  {name:<14} SM median {s['sm_mhz_median']:.0f} MHz (min {s['sm_mhz_min']:.0f}), "
                  f"power median {s['power_w_median']:.0f} W, throttled samples {100 * s['throttled_frac']:.1f}%")


def step_summary(args):
    groups = sorted(p.parents[1] for p in pathlib.Path("optimization_results").glob(f"*/{FID[args.set]}/summary.csv"))
    if not groups:
        raise SystemExit(f"no `whole --set {args.set}` results yet")
    for g in groups[-2:]:
        summarize(g, args.set)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["check", "bw", "whole", "summary", "profile", "backfill"])
    ap.add_argument("--group", help="backfill: optimization_results/YYYYMMDD-HHMM of a finished `whole` run")
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--set", choices=["open", "ablation", "baseline", "extra", "final", "mdta2", "full", "qk", "main", "quick"], default="open",
                    help="open: open items 3/5 arms; ablation: Hybrid / M3 / M4 / M5 / CUDA Graph on top of B")
    ap.add_argument("--force", action="store_true", help="run `whole` even if the GPU is busy (results not comparable)")
    ap.add_argument("--only", nargs="+", help="profile: run only these PROFILE_ARMS names")
    a = ap.parse_args()
    {"check": step_check, "bw": step_bw, "whole": step_whole, "summary": step_summary, "profile": step_profile, "backfill": step_backfill}[a.step](a)
