"""RCTM W2 / Q1: why block-diagonal MDTA wins. Times the Gram GEMM and the output GEMM separately on every
MDTA level shape, records which kernels run (name, grid, block) and compares against a layout-matched split-K.

Variants of the Gram G = q k^T (FP16, batch 1, after L2 normalisation):
  perhead_nchw     official: (heads, ch, n) @ (heads, n, ch) batched GEMM on contiguous NCHW-head tensors
  perhead_nhwc     same batched GEMM on strided views of the NHWC (n, C) tensor (layout-matched, no split)
  splitk<s>_nhwc   layout-matched split-K: n cut into s chunks, (heads*s) batched GEMMs, then sum over s
  blockdiag        ONE (C x n) @ (n x C) mm on NHWC, keep the diagonal head blocks (what Exp D/E use)
Output GEMM: perhead (heads, ch, ch) @ (heads, ch, n) vs blockdiag (n x C) @ (C x C).

  python rebuttal/RCTM/r3_mdta_microbench.py                 # timing + kernel list -> optimization_results/.../rctm_r3_mdta/
  python rebuttal/RCTM/r3_mdta_microbench.py --ncu-pass      # run each variant once inside NVTX ranges, for Nsight Compute

Nsight Compute (SM activity, DRAM bytes, grid), from the repo root:
  ncu --nvtx --nvtx-include "regex:rctm.*/" --metrics gpu__time_duration.sum,launch__grid_size,launch__block_size,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__cycles_active.avg,dram__bytes_read.sum,dram__bytes_write.sum \
--csv --log-file rctm_r3_ncu.csv python rebuttal/RCTM/r3_mdta_microbench.py --ncu-pass
"""
import argparse
import csv
import datetime
import json
import pathlib
import statistics
import time

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
# (C, heads, side) of the 44 MDTA blocks: encoder/decoder levels 1-3, latent, refinement (dim 96 at full res)
LEVELS = lambda S: [(48, 1, S), (96, 1, S), (96, 2, S // 2), (192, 4, S // 4), (384, 8, S // 8)]
SPLITS = (4, 8, 16, 32)


def tensors(c, heads, side):
    n = side * side
    qkv = torch.randn(n, 3 * c, device="cuda", dtype=torch.float16)          # NHWC (n, 3C), as after qkv_dwconv
    q, k, v = (F.normalize(t, dim=0) if i < 2 else t for i, t in enumerate(qkv.split(c, dim=1)))
    ch = c // heads
    q_nchw = q.t().reshape(heads, ch, n).contiguous()
    k_nchw = k.t().reshape(heads, ch, n).contiguous()
    v_nchw = v.t().reshape(heads, ch, n).contiguous()
    attn = torch.softmax(torch.randn(heads, ch, ch, device="cuda"), -1).half()
    eye = torch.eye(heads, device="cuda", dtype=torch.float16)
    a_bd = torch.einsum("gij,gk->gikj", attn, eye).reshape(c, c)
    return dict(q=q, k=k, v=v, q_nchw=q_nchw, k_nchw=k_nchw, v_nchw=v_nchw, attn=attn, a_bd=a_bd, n=n, ch=ch)


def variants(t, heads):
    n, ch, q, k = t["n"], t["ch"], t["q"], t["k"]
    qh = q.view(n, heads, ch).permute(1, 2, 0)          # (heads, ch, n) strided view of NHWC
    kh = k.view(n, heads, ch).permute(1, 0, 2)          # (heads, n, ch)
    gram = {
        "perhead_nchw": lambda: torch.bmm(t["q_nchw"], t["k_nchw"].transpose(1, 2)),
        "perhead_nhwc": lambda: torch.bmm(qh, kh),
        "blockdiag": lambda: torch.mm(q.t(), k),
    }
    for s in SPLITS:
        if n % s == 0:
            qs = q.view(s, n // s, heads, ch).permute(2, 0, 3, 1).reshape(heads * s, ch, n // s)
            ks = k.view(s, n // s, heads, ch).permute(2, 0, 1, 3).reshape(heads * s, n // s, ch)
            gram[f"splitk{s}_nhwc"] = (lambda qs=qs, ks=ks, s=s:
                                       torch.bmm(qs, ks).view(heads, s, ch, ch).sum(1))
    out = {
        "perhead": lambda: torch.bmm(t["attn"], t["v_nchw"]),
        "blockdiag": lambda: torch.mm(t["v"], t["a_bd"].t()),
    }
    return gram, out


def bench(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in ev:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in ev)


def kernels(fn, trace_path):
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    evs = json.loads(trace_path.read_text())["traceEvents"]
    return [{"kernel": e["name"][:90], "grid": e.get("args", {}).get("grid"), "block": e.get("args", {}).get("block"),
             "us": e.get("dur")} for e in evs if e.get("cat") == "kernel"]


def main(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    gpu = torch.cuda.get_device_name(0)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    if a.ncu_pass:
        for S in a.sizes:
            for c, heads, side in LEVELS(S):
                t = tensors(c, heads, side)
                gram, out = variants(t, heads)
                for kind, d in (("gram", gram), ("out", out)):
                    for name, fn in d.items():
                        fn()
                        torch.cuda.synchronize()
                        torch.cuda.nvtx.range_push(f"rctm_{kind}_{name}_C{c}_h{heads}_{side}")
                        fn()
                        torch.cuda.synchronize()
                        torch.cuda.nvtx.range_pop()
        return
    out_dir = ROOT / "optimization_results" / datetime.datetime.now().strftime("%Y%m%d-%H%M") / "rctm_r3_mdta"
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "traces").mkdir()
    rows, klist = [], []
    for S in a.sizes:
        for c, heads, side in LEVELS(S):
            t = tensors(c, heads, side)
            gram, outg = variants(t, heads)
            n, ch = t["n"], t["ch"]
            for kind, d in (("gram", gram), ("out", outg)):
                for name, fn in d.items():
                    ms = bench(fn)
                    useful = 2 * heads * ch * ch * n                       # FLOPs the model actually needs
                    issued = 2 * c * c * n if name == "blockdiag" else useful
                    rows.append(dict(size=S, C=c, heads=heads, side=side, gemm=kind, variant=name, ms=ms,
                                     useful_tflops=useful / ms / 1e9, issued_tflops=issued / ms / 1e9))
                    for kr in kernels(fn, out_dir / "traces" / f"{S}_{c}_{heads}_{kind}_{name}.json"):
                        klist.append(dict(size=S, C=c, heads=heads, gemm=kind, variant=name, **kr))
                    print(f"{S:5d} C={c:3d} h={heads} {side:4d}² {kind:4s} {name:15s} {ms * 1e3:8.1f} us  "
                          f"{useful / ms / 1e9:6.2f} useful TFLOP/s", flush=True)
    for path, data in (("timing.csv", rows), ("kernels.csv", klist)):
        with open(out_dir / path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (out_dir / "env.json").write_text(json.dumps({"gpu": gpu, "sm_count": sms, "torch": torch.__version__,
                                                  "cuda": torch.version.cuda, "sizes": a.sizes}, indent=1))
    print("saved", out_dir, f"(SM count {sms}; grid sizes per kernel in kernels.csv)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[512, 1024])
    ap.add_argument("--ncu-pass", action="store_true")
    main(ap.parse_args())
