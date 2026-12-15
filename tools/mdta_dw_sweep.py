"""Tile sweep for the MDTA depthwise 3x3 + sum-of-squares kernel (optimizations/mdta_dwnorm.py) on this GPU.

  python tools/mdta_dw_sweep.py

For every MDTA qkv shape of the 256²/512²/1024² models (3C channels, H x W) times each candidate
[ROWS, COLS, CH, num_warps] with triton.testing.do_bench (median), after checking the output against
cuDNN (FP16 tolerance) and the sums of squares against PyTorch. Also times the replaced path
(cuDNN depthwise + PyTorch sum of squares over q, k) for reference.

Writes optimizations/mdta_dw_configs/<gpu name>.json (read by mdta_dwnorm.py; "c3,h,w" -> config)
and a copy plus sweep.csv in a fresh optimization_results/YYYYMMDD-HHMM/mdta_dw_sweep/.
"""
import csv
import datetime
import importlib.util
import json
import pathlib
import time

import torch
import triton

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_sweep_mdta_dwnorm", ROOT / "optimizations" / "mdta_dwnorm.py")
dwn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dwn)

# Restormer (dim 48, blocks [4, 6, 6, 8], refinement 4): MDTA qkv channels 3*dim at each level.
LAYOUT = lambda S: [(144, S, 4), (288, S // 2, 12), (576, S // 4, 12), (1152, S // 8, 8), (288, S, 8)]
CONFIGS = [(r, c, ch, w) for r in (4, 8, 16) for c in (8, 16) for ch in (32, 64, 128) for w in (4, 8)]


def main():
    bench = lambda fn: triton.testing.do_bench(fn, warmup=10, rep=50, return_mode="median")
    shapes = sorted({(c3, s) for S in (256, 512, 1024) for c3, s, _ in LAYOUT(S)})
    out_dir = ROOT / "optimization_results" / datetime.datetime.now().strftime("%Y%m%d-%H%M") / "mdta_dw_sweep"
    out_dir.mkdir(parents=True, exist_ok=False)
    rows, best = [], {}
    t0 = time.time()
    torch.manual_seed(0)
    with torch.no_grad():
        for c3, s in shapes:
            n_norm = 2 * c3 // 3
            conv = torch.nn.Conv2d(c3, c3, 3, padding=1, groups=c3, bias=False).cuda().half()
            x = torch.randn(1, c3, s, s, device="cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
            ref = conv(x)
            ref_ss = ref[:, :n_norm].float().square().sum(dim=(2, 3))
            base_ms = bench(lambda: conv(x)[:, :n_norm].float().square().sum(dim=(2, 3)))
            res, bad = {}, 0
            for cfg in CONFIGS:
                try:
                    y, ss = dwn.dw3x3_sumsq(x, conv, n_norm, cfg)
                    ok = (y.float() - ref.float()).abs().max().item() <= 4e-3 * max(1.0, ref.abs().max().item()) \
                        and ((ss - ref_ss).abs() / ref_ss.clamp_min(1e-6)).max().item() <= 1e-2
                    if not ok:
                        bad += 1
                        continue
                    res[cfg] = bench(lambda: dwn.dw3x3_sumsq(x, conv, n_norm, cfg))
                except Exception as e:  # e.g. out of resources
                    print(f"  skip {cfg}: {type(e).__name__}")
            top = sorted(res.items(), key=lambda kv: kv[1])
            heur = dwn._config(s, s)
            best[(c3, s)] = (top[0][0], top[0][1], res.get(heur), base_ms)
            print(f"c3={c3:5d} side={s:5d}: cuDNN+sumsq {base_ms:7.3f} ms | best {top[0][1]:7.3f} ms {top[0][0]} "
                  f"({base_ms / top[0][1]:.2f}x) | default {heur} {res.get(heur, float('nan')):.3f} ms | "
                  f"mismatch {bad}  [{time.time() - t0:.0f}s]", flush=True)
            rows.append(dict(c3=c3, side=s, variant="cudnn_dw_plus_sumsq", rows="", cols="", ch="", warps="", ms=base_ms))
            rows += [dict(c3=c3, side=s, variant="triton", rows=k[0], cols=k[1], ch=k[2], warps=k[3], ms=v)
                     for k, v in res.items()]
            del x, ref, conv
            torch.cuda.empty_cache()

    print("\nper-forward MDTA depthwise + Q/K norms (microbenchmark, ms)")
    print(f"{'input':>6} {'cuDNN+sumsq':>12} {'default tile':>13} {'best tile':>10}")
    for S in (256, 512, 1024):
        base = sum(n * best[(c, s)][3] for c, s, n in LAYOUT(S))
        dflt = sum(n * (best[(c, s)][2] or float("nan")) for c, s, n in LAYOUT(S))
        bst = sum(n * best[(c, s)][1] for c, s, n in LAYOUT(S))
        print(f"{S:>5}² {base:12.2f} {dflt:13.2f} {bst:10.2f}")

    with open(out_dir / "sweep.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cfg = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "triton": triton.__version__,
           "source": str((out_dir / "sweep.csv").relative_to(ROOT)),
           "format": "c3,height,width -> [ROWS, COLS, CH, num_warps]",
           "configs": {f"{c},{s},{s}": list(best[(c, s)][0]) for c, s in shapes}}
    path = dwn.gpu_config_path()
    path.parent.mkdir(exist_ok=True)
    text = json.dumps(cfg, indent=1) + "\n"
    path.write_text(text)
    (out_dir / path.name).write_text(text)
    print(f"\nsaved {path.relative_to(ROOT)} and {(out_dir / path.name).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
