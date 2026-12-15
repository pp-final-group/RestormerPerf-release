"""RCTM W1 / Q2 (also inzq W2, ASXq Q3): fixed Exp E vs per-GPU module selection, on shapes not used for tuning.

Arms (each in its own subprocess and compile cache, run in forward then reverse order):
  eager                  FP16 Eager (baseline)
  final                  Exp E, fixed (full_system.build_best_qkfold)
  final_resfuse          Exp E + Residual Projection Fusion everywhere (Exp F)
  final_auto             Exp E + modules switched per GPU by module_policy.json (resfuse on T4 only)
  final_fallback_tiles   Exp E with every GDFN shape on DEFAULT_CONFIG (4,16,64,4): tile-table ablation
  perhead_bloop          B-loop GDFN + official per-head MDTA      } per-head vs block-diagonal attention
  blockdiag_bloop        B-loop GDFN + block-diagonal MDTA         } (no qkfold in either)
FP32 Eager runs once as the fidelity reference (not timed against).

Default shapes: 512x512 and 1024x1024 (tile table has entries: tuned) and 720x1280 (GoPro native) and
768x768 (no entries: unseen). Input = one GoPro reference input bicubic-resized to each shape, or --image.

  python rebuttal/RCTM/r2_selection.py
  python rebuttal/RCTM/r2_selection.py --shapes 720x1280 --arms eager final final_auto
"""
import argparse
import csv
import json
import math
import os
import pathlib
import statistics
import subprocess
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location

ROOT = pathlib.Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "tools" / "baseline"))

AD = "rebuttal/RCTM/adapters.py:"
ARMS = {
    "eager": None,
    "final": "optimizations/full_system.py:build_best_qkfold",
    "final_resfuse": "optimizations/full_system.py:build_best_qkfold_resfuse",
    "final_auto": AD + "build_final_auto",
    "final_fallback_tiles": AD + "build_final_fallback_tiles",
    "perhead_bloop": "optimizations/gdfn_dwgate_rows_loop.py:build_rows_loop",
    "blockdiag_bloop": "optimizations/mdta_blockdiag.py:build_rows_loop_mdta",
}
PAIRS = {"final_resfuse": "final", "final_auto": "final", "final_fallback_tiles": "final", "blockdiag_bloop": "perhead_bloop"}


# ------------------------------------------------------------------ worker (one arm, one subprocess)
def worker(a):
    import numpy as np
    import torch
    from common import build_official_model
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(2026)
    dtype = torch.float32 if a.arm == "eager_fp32" else torch.float16
    model = build_official_model(ROOT / "basicsr/models/archs/restormer_arch.py",
                                 ROOT / "optimization_reference/checkpoints/motion_deblurring.pth", "motion_deblur")
    model = model.to(device="cuda", dtype=dtype).eval()
    spec_str = ARMS.get(a.arm)
    if spec_str:
        path, fn = spec_str.rsplit(":", 1)
        spec = spec_from_file_location("_rctm_adapter", ROOT / path)
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = getattr(mod, fn)(model).eval()
    out_dir = pathlib.Path(a.out)
    res = {}
    with torch.no_grad():
        for shape in a.shapes:
            x = torch.from_numpy(np.load(out_dir / "inputs" / f"{shape}.npy")).cuda().to(dtype)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            y = model(x)
            torch.cuda.synchronize()
            first = time.perf_counter() - t
            for _ in range(a.warmup):
                model(x)
            meds = []
            for _ in range(a.repeats):
                ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(a.iters)]
                for s, e in ev:
                    s.record()
                    model(x)
                    e.record()
                torch.cuda.synchronize()
                meds.append(statistics.median(s.elapsed_time(e) for s, e in ev))
            res[shape] = {"gpu_ms": statistics.median(meds), "repeat_medians": meds, "first_forward_s": first,
                          "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20}
            if a.save:
                np.save(out_dir / "outputs" / f"{a.arm}_{shape}.npy", y.float().cpu().numpy())
            del x, y
            torch.cuda.empty_cache()
    res["_gpu"] = torch.cuda.get_device_name(0)
    (out_dir / "runs" / f"{a.arm}_{a.tag}.json").write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------ driver
def make_inputs(out, shapes, image):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from common import read_image_rgb
    if image is None:
        cands = sorted((ROOT / "optimization_reference/datasets").glob("**/gopro_1024/**/input/*.png")) or \
                sorted((ROOT / "optimization_reference/datasets").glob("**/input/*.png"))
        if not cands:
            raise SystemExit("no reference input image found; pass --image path/to/blurred.png")
        image = cands[0]
    src = torch.from_numpy(read_image_rgb(pathlib.Path(image))).permute(2, 0, 1)[None].float() / 255
    (out / "inputs").mkdir()
    for shape in shapes:
        h, w = map(int, shape.split("x"))
        if h % 8 or w % 8:
            raise SystemExit(f"{shape}: height and width must be multiples of 8")
        x = F.interpolate(src, size=(h, w), mode="bicubic", align_corners=False).clamp(0, 1)
        np.save(out / "inputs" / f"{shape}.npy", x.numpy())
    return str(image)


def spawn(a, out, arm, tag, save):
    cache = out / "cache" / f"{arm}_{tag}"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
               TRITON_CACHE_DIR=str(cache / "triton"), CUDA_CACHE_PATH=str(cache / "cuda"))
    env.pop("GDFN_ROWS_CONFIG", None)
    cmd = [sys.executable, __file__, "--worker", "--arm", arm, "--tag", tag, "--out", str(out), "--shapes", *a.shapes,
           "--warmup", str(a.warmup), "--iters", str(a.iters), "--repeats", str(a.repeats)] + (["--save"] if save else [])
    print(f"=== {arm} [{tag}]", flush=True)
    with open(out / "logs" / f"{arm}_{tag}.log", "w") as log:
        if subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode:
            raise SystemExit(f"{arm} [{tag}] failed; see {log.name}")


def fidelity(out, arm, shape):
    import numpy as np
    y = np.load(out / "outputs" / f"{arm}_{shape}.npy").astype(np.float64)
    r = np.load(out / "outputs" / f"eager_fp32_{shape}.npy").astype(np.float64)
    mse = float(((y - r) ** 2).mean())
    return (math.inf if mse == 0 else 10 * math.log10(1 / mse)), float(np.abs(y - r).max())


def summarize(out):
    out = pathlib.Path(out)
    meta = json.loads((out / "meta.json").read_text())
    runs = {}
    for f in (out / "runs").glob("*.json"):
        arm, tag = f.stem.rsplit("_", 1)
        runs.setdefault(arm, {})[tag] = json.loads(f.read_text())
    rows = []
    for shape in meta["shapes"]:
        for arm in [x for x in ARMS if x in runs]:
            fw, rv = runs[arm]["fwd"][shape]["gpu_ms"], runs[arm]["rev"][shape]["gpu_ms"]
            row = {"shape": shape, "tuned": shape in meta["tuned_shapes"], "arm": arm, "ms_fwd": fw, "ms_rev": rv,
                   "peak_alloc_mib": runs[arm]["fwd"][shape]["peak_alloc_mib"]}
            for label, ref in (("vs_eager", "eager"), ("vs_paired", PAIRS.get(arm))):
                if ref in runs:
                    row[f"{label}_fwd"] = runs[ref]["fwd"][shape]["gpu_ms"] / fw
                    row[f"{label}_rev"] = runs[ref]["rev"][shape]["gpu_ms"] / rv
            row["psnr_vs_fp32_db"], row["max_abs_err_vs_fp32"] = fidelity(out, arm, shape)
            rows.append(row)
    fields = ["shape", "tuned", "arm", "ms_fwd", "ms_rev", "vs_eager_fwd", "vs_eager_rev", "vs_paired_fwd", "vs_paired_rev",
              "psnr_vs_fp32_db", "max_abs_err_vs_fp32", "peak_alloc_mib"]
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{out}  GPU: {meta['gpu']}  (vs_paired: resfuse/auto/fallback vs final; blockdiag vs perhead)")
    print(f"{'shape':>9} {'arm':<21} {'ms fwd/rev':>15} {'vs eager':>13} {'vs paired':>13} {'PSNR32':>7} {'maxerr':>8}")
    g = lambda r, k: f"{r[k + '_fwd']:.3f}/{r[k + '_rev']:.3f}" if k + "_fwd" in r else "-"
    for r in rows:
        tag = "" if r["tuned"] else "*"
        print(f"{r['shape'] + tag:>9} {r['arm']:<21} {r['ms_fwd']:7.2f}/{r['ms_rev']:<7.2f} {g(r, 'vs_eager'):>13} "
              f"{g(r, 'vs_paired'):>13} {r['psnr_vs_fp32_db']:7.2f} {r['max_abs_err_vs_fp32']:8.2e}")
    print("* = shape not in the tile table (unseen)")


def run(a):
    sys.path.insert(0, str(ROOT / "tools"))
    _s = spec_from_file_location("_rctm_open_items", ROOT / "tools/open_items.py")
    oi = module_from_spec(_s)
    _s.loader.exec_module(oi)
    oi.gpu_idle_or_die(a.force)
    out = oi.new_group() / "rctm_r2_selection"
    out.mkdir()
    for d in ("runs", "outputs", "logs", "cache"):
        (out / d).mkdir()
    image = make_inputs(out, a.shapes, a.image)
    import torch
    sys.path.insert(0, str(ROOT / "optimizations"))
    rows = _spec_rows()
    _, table = rows.load_table()
    tuned = [s for s in a.shapes if all((h, side, side) in table for h, side, _ in
                                        oi.LAYOUT(int(s.split("x")[0]))) and s.split("x")[0] == s.split("x")[1]]
    (out / "meta.json").write_text(json.dumps({"shapes": a.shapes, "tuned_shapes": tuned, "arms": a.arms, "image": image,
                                               "gpu": torch.cuda.get_device_name(0), "warmup": a.warmup, "iters": a.iters,
                                               "repeats": a.repeats}, indent=1))
    subprocess.run("git rev-parse HEAD; git status --short", shell=True, stdout=open(out / "git.txt", "w"))
    spawn(a, out, "eager_fp32", "ref", save=True)
    for arm in a.arms:
        spawn(a, out, arm, "fwd", save=True)
    for arm in reversed(a.arms):
        spawn(a, out, arm, "rev", save=False)
    summarize(out)


def _spec_rows():
    s = spec_from_file_location("_rctm_rows", ROOT / "optimizations/gdfn_dwgate_rows.py")
    m = module_from_spec(s)
    sys.modules[s.name] = m
    s.loader.exec_module(m)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["512x512", "1024x1024", "720x1280", "768x768"], help="HxW")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--image", help="blurred input image to resize (default: first GoPro reference input)")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summarize", metavar="DIR", help="rebuild summary.csv for a finished rctm_r2_selection folder")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--arm", help=argparse.SUPPRESS)
    ap.add_argument("--tag", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    ap.add_argument("--save", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        worker(a)
    elif a.summarize:
        summarize(a.summarize)
    else:
        run(a)
