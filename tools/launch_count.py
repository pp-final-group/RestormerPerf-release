"""Kernel launches per forward from the torch.profiler traces written by `open_items.py profile` (no GPU).

Explains small-input (256²) results: when the GPU is mostly idle, latency follows the number of kernel
launches and host overhead rather than GPU work. For each arm and size prints, per forward:
  kernels    GPU kernel (+memset/memcpy) events
  launches   CUDA runtime/driver launch calls on the host (cudaLaunchKernel, cuLaunchKernel, ...)
  gpu ms     summed GPU kernel time
  host ms    summed duration of those launch calls on the host
Profiler counts are inflated vs. uninstrumented runs: compare arms only.

  python tools/launch_count.py <profile group> [--arms pf_b_rows pf_bloop_mdta ...] [--sizes 256 512]

Reads <group>/<arm>/profile_torch_<size>/{trace.json,profile_meta.json} (read-only); writes
launch_count.csv to a fresh optimization_results/<ts>/pf_launch/.
"""
import argparse
import csv
import datetime
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
GPU_CATS = ("kernel", "gpu_memset", "gpu_memcpy")
LAUNCH_CATS = ("cuda_runtime", "cuda_driver")


def count(folder):
    steps = json.loads((folder / "profile_meta.json").read_text())["profiled_steps"]
    ev = json.loads((folder / "trace.json").read_text())
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    kernels = gpu_us = launches = host_us = 0
    for e in ev:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "").lower()
        if cat in GPU_CATS:
            kernels += 1
            gpu_us += e.get("dur", 0)
        elif cat in LAUNCH_CATS and "launch" in e.get("name", "").lower():
            launches += 1
            host_us += e.get("dur", 0)
    return {"kernels": kernels / steps, "launches": launches / steps,
            "gpu_ms": gpu_us / 1000.0 / steps, "host_launch_ms": host_us / 1000.0 / steps}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=pathlib.Path)
    ap.add_argument("--arms", nargs="+")
    ap.add_argument("--sizes", nargs="+", type=int, default=[256, 512])
    a = ap.parse_args()
    group = a.group if a.group.is_absolute() else ROOT / a.group
    arms = a.arms or sorted(p.name for p in group.iterdir() if p.is_dir() and p.name.startswith("pf_") and p.name != "pf_audit")
    rows = []
    for size in a.sizes:
        print(f"\n--- {size}²: per forward ---")
        print(f"{'arm':<26}{'kernels':>10}{'launches':>10}{'gpu ms':>10}{'host launch ms':>16}")
        for arm in arms:
            folder = group / arm / f"profile_torch_{size}"
            if not (folder / "trace.json").exists():
                print(f"{arm:<26}  (no trace)")
                continue
            r = count(folder)
            rows.append({"size": size, "arm": arm, **r})
            print(f"{arm:<26}{r['kernels']:>10.0f}{r['launches']:>10.0f}{r['gpu_ms']:>10.2f}{r['host_launch_ms']:>16.2f}")
    if not rows:
        raise SystemExit("no traces found")
    while True:
        out = ROOT / "optimization_results" / datetime.datetime.now().strftime("%Y%m%d-%H%M") / "pf_launch"
        try:
            out.mkdir(parents=True)
            break
        except FileExistsError:
            import time
            time.sleep(61)
    with open(out / "launch_count.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nsource: {group} (torch.profiler; inflated vs. uninstrumented, compare arms only)")
    print(f"saved {out.relative_to(ROOT)}/launch_count.csv")


if __name__ == "__main__":
    main()
