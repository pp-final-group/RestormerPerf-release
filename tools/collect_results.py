#!/usr/bin/env python3
"""Collect the paper experiments of this machine into paper_experiments/results/<env>/.

Last step of paper_experiments/experiment_commands.txt; can also be run by hand at any time.
Reads the queue state and logs written by tools/run_when_idle.py and produces the folder format
of paper_experiments/results/README.md:

  ENVIRONMENT.md   hardware/software, filled in automatically ("備註" section is kept on rerun)
  STATUS.md        one row per step: phase, command, result group, status, attempts, log
  P<n>_<name>/     one folder per phase of experiment_commands.txt:
                   README.md (shown by GitHub: steps, groups, and the summary tables from the logs),
                   the groups of that phase (without *_cache, *.npy, trace.json);
                   P1 also holds the GDFN / MDTA tile tables of this GPU
  logs/            NN.log of every step and the queue state file

Environment name: --env, else $RESULTS_ENV, else derived from the GPU name (e.g. GPU4090, GPUT4).
"""
import argparse, json, os, platform, re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "paper_experiments" / "experiment_commands.txt"
RUNDIR = ROOT / "optimization_results" / "queue_runs"
GROUP_PATTERNS = [
    r"Experiment saved to \S*optimization_results/(\d{8}-\d{4})/",
    r"done: optimization_results/(\d{8}-\d{4})\b",
    r"saved optimization_results/(\d{8}-\d{4})/",
    r"Saved to \S*optimization_results/(\d{8}-\d{4})/",
]
NOTE_HEADER = "## 備註"
PHASE_DIRS = {"P0": "P0_correctness", "P1": "P1_tile_tables", "P2": "P2_main", "P3": "P3_qk",
              "P4": "P4_full", "P5": "P5_baseline", "P6": "P6_profile", "P7": "P7_launch"}
# steps whose log is itself a result table, shown in the phase README
TABLE_STEPS = ("summary --set", "profile_breakdown.py", "launch_count.py", "open_items.py check",
               "tests/test_", "verify_reference.py", "b_steps.py b2")
IGNORE = shutil.ignore_patterns("*_cache", "*.npy", "trace.json", "__pycache__")


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except Exception:
        return ""


def gpu_info():
    import torch
    name = torch.cuda.get_device_name(0)
    p = torch.cuda.get_device_properties(0)
    slug = re.sub("[^a-z0-9]+", "_", name.lower()).strip("_")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
    q = lambda f: sh(f"nvidia-smi -i {vis} --query-gpu={f} --format=csv,noheader,nounits")
    try:
        import triton
        tv = triton.__version__
    except Exception:
        tv = "—"
    return {
        "name": name, "slug": slug, "mem": f"{p.total_memory // 2**20} MiB",
        "cc": f"{p.major}.{p.minor}", "driver": q("driver_version") or "—",
        "power": (q("power.limit") + " W") if q("power.limit") else "—",
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": str(torch.backends.cudnn.version()),
        "triton": tv,
    }


def env_name(info, given):
    if given:
        return given
    model = re.sub(r"(?i)\b(nvidia|geforce|rtx|gtx|tesla|laptop gpu)\b", " ", info["name"])
    name = "GPU" + re.sub(r"[^A-Za-z0-9]+", "", model)
    # reuse an existing folder of the same GPU (e.g. GPUT4 -> GPUT4-Colab, GPU5060Ti -> GPU5060ti)
    base = ROOT / "paper_experiments" / "results"
    for d in sorted(base.iterdir()) if base.exists() else []:
        if d.is_dir() and re.sub(r"[^a-z0-9]", "", d.name.lower()).startswith(name.lower()):
            return d.name
    return name


PHASE_TITLES = {}


def queue_steps():
    """[(phase, raw line)] in file order."""
    steps, phase = [], "—"
    for line in QUEUE.read_text().splitlines():
        s = line.strip()
        m = re.match(r"#\s*=+\s*(P\d+)\.?\s*(.*)", s)
        if m:
            phase = m.group(1)
            PHASE_TITLES[phase] = m.group(2).strip()
        elif s and not s.startswith("#"):
            steps.append((phase, s))
    return steps


def logs_by_command(logdir):
    """command text -> (log file, text of its last attempt)."""
    out = {}
    for f in sorted(logdir.glob("*.log")):
        text = f.read_text(errors="replace")
        parts = re.split(r"^# \S+ GPU \S+ attempt \d+: (.*)$", text, flags=re.M)
        for k in range(1, len(parts) - 1, 2):
            out[parts[k].strip()] = (f, parts[k + 1])
    return out


def logs_by_file(f):
    text = f.read_text(errors="replace")
    parts = re.split(r"^# \S+ GPU \S+ attempt \d+: (.*)$", text, flags=re.M)
    return {parts[k].strip(): (f, parts[k + 1]) for k in range(1, len(parts) - 1, 2)}


def groups_in(text):
    found = []
    for pat in GROUP_PATTERNS:
        for g in re.findall(pat, text):
            if g not in found:
                found.append(g)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default=os.environ.get("RESULTS_ENV"), help="results folder name (default: from GPU name)")
    ap.add_argument("--owner", default=os.environ.get("RESULTS_OWNER", "（請填寫）"))
    ap.add_argument("--platform", default=os.environ.get("RESULTS_PLATFORM", "（請填寫，例如：個人電腦、Colab、共用工作站）"))
    args = ap.parse_args()

    info = gpu_info()
    env = env_name(info, args.env)
    dest = ROOT / "paper_experiments" / "results" / env
    (dest / "logs").mkdir(parents=True, exist_ok=True)

    spath, logdir = RUNDIR / f"{QUEUE.stem}.state.json", RUNDIR / f"{QUEUE.stem}.logs"
    state = json.loads(spath.read_text())["steps"] if spath.exists() else {}
    logs = logs_by_command(logdir) if logdir.exists() else {}

    # STATUS rows + groups to copy
    rows, groups, gpus, retried, ok = [], [], set(), [], 0
    phases = {}  # phase -> {"steps": [(cmd, status, groups)], "tables": [(cmd, text)], "groups": []}
    for i, (phase, raw) in enumerate(queue_steps()):
        st = state.get(raw, {})
        cmd = st.get("cmd") or re.sub(r"^\[any-gpu\]\s*", "", raw)
        own = logdir / f"{i:02d}.log"  # run_when_idle numbers logs by step index
        log = None
        if own.exists():
            log = logs_by_file(own).get(cmd)
        log = log or logs.get(cmd)
        gs = groups_in(log[1]) if log else []
        if "collect_results.py" in raw:
            status = "✅（本步驟）"
        elif st.get("status") == "completed":
            status = "✅"
        elif st.get("status") in ("failed", "error") or (st.get("returncode") not in (None, 0)):
            status = f"❌ rc={st.get('returncode')}"
        elif st.get("status") == "running":
            status = "⏳ 執行中"
        else:
            status = "⏳ 未執行"
        ok += status.startswith("✅")
        if "gpu" in st:
            gpus.add(str(st["gpu"]))
        if st.get("attempts", 0) > 1 or st.get("interrupted_by"):
            retried.append(f"`{cmd[:60]}`：{st.get('attempts')} 次")
        ph = phases.setdefault(phase, {"steps": [], "tables": [], "groups": []})
        ph["steps"].append((cmd, status, gs))
        if log and any(k in cmd for k in TABLE_STEPS):
            ph["tables"].append((cmd, log[1].strip()))
        if not raw.startswith("[any-gpu]") or "profile" in raw or "launch_count" in raw:
            ph["groups"] += [g for g in gs if g not in ph["groups"]]
            groups += [g for g in gs if g not in groups]
        short = cmd if len(cmd) <= 90 else cmd[:87] + "…"
        short = short.replace("|", "\\|")
        rows.append(f"| {phase} | `{short}` | {', '.join(gs) or '—'} | {status} | "
                    f"{st.get('attempts', '—')} | {('logs/' + log[0].name) if log else '—'} |")

    # copy groups into their phase folder
    copied = []
    for phase, ph in phases.items():
        for g in ph["groups"]:
            src = ROOT / "optimization_results" / g
            if src.is_dir():
                shutil.copytree(src, dest / PHASE_DIRS.get(phase, phase) / g, ignore=IGNORE, dirs_exist_ok=True)
                copied.append(g)
    if logdir.exists():
        for f in logdir.glob("*.log"):
            shutil.copy2(f, dest / "logs" / f.name)
    if spath.exists():
        shutil.copy2(spath, dest / "logs" / spath.name)
    tiles = []
    for kind, d in (("gdfn_rows", "gdfn_rows_configs"), ("mdta_dw", "mdta_dw_configs")):
        src = ROOT / "optimizations" / d / f"{info['slug']}.json"
        if src.exists():
            (dest / PHASE_DIRS["P1"]).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / PHASE_DIRS["P1"] / f"{kind}_{info['slug']}.json")
            tiles.append(f"{kind}_{info['slug']}.json")

    # one README.md per phase (GitHub shows it when the folder is opened)
    for phase, ph in phases.items():
        if phase not in PHASE_DIRS:
            continue
        d = dest / PHASE_DIRS[phase]
        d.mkdir(parents=True, exist_ok=True)
        lines = [f"# {phase}. {PHASE_TITLES.get(phase, '')}", "",
                 "本檔由 `tools/collect_results.py` 產生。說明見 `paper_experiments/README.md` 第 3、8 節。", "",
                 "| 指令 | 結果組別 | 狀態 |", "|---|---|---|"]
        for cmd, status, gs in ph["steps"]:
            label = "（反序）" if "--reverse" in cmd else "（正序）" if "whole --set" in cmd else ""
            links = ", ".join(f"[`{g}`]({g}/)" if g in ph["groups"] else f"`{g}`" for g in gs) or "—"
            short = (cmd if len(cmd) <= 90 else cmd[:87] + "…").replace("|", "\\|")
            lines.append(f"| `{short}` | {links}{label} | {status} |")
        if phase == "P1" and tiles:
            lines += ["", "Tile 表：" + "、".join(f"[`{t}`]({t})" for t in tiles)]
        for cmd, text in ph["tables"]:
            lines += ["", f"## `{cmd if len(cmd) <= 100 else cmd[:97] + '…'}`", "", "```text", text, "```"]
        (d / "README.md").write_text("\n".join(lines) + "\n")

    # ENVIRONMENT.md (keep the hand-written 備註 section)
    envf, note = dest / "ENVIRONMENT.md", ""
    if envf.exists() and NOTE_HEADER in envf.read_text():
        note = envf.read_text().split(NOTE_HEADER, 1)[1].strip()
    if not note:
        note = "- （請填寫：GPU 是否與他人共用、執行期間的異常狀況等）"
    auto = [f"- 佇列步驟實際使用的 GPU index：{', '.join(sorted(gpus)) or '—'}。"]
    auto.append("- 有步驟被中止重跑：" + "；".join(retried) + "。" if retried else "- 所有步驟皆一次完成，沒有中止重跑。")
    commit = sh("git rev-parse HEAD") or "—"
    envf.write_text(f"""# {env}

本檔由 `tools/collect_results.py` 產生；「備註」一節為手寫，重新產生時保留。

| 項目 | 值 |
|---|---|
| 負責人 | {args.owner} |
| 執行平台 | {args.platform} |
| GPU | {info['name']} |
| 記憶體 | {info['mem']} |
| Compute capability | {info['cc']} |
| Driver | {info['driver']} |
| 功耗上限 | {info['power']} |
| 作業系統 | {platform.system()} {platform.release()} |
| Python | {platform.python_version()} |
| PyTorch／CUDA | {info['torch']}／{info['cuda']} |
| cuDNN | {info['cudnn']} |
| Triton | {info['triton']} |
| repo commit（收集時） | `{commit}` |

## 自動檢查

{chr(10).join(auto)}

{NOTE_HEADER}

{note}
""")

    done = ok
    (dest / "STATUS.md").write_text(f"""# {env}：實驗狀態

本檔由 `tools/collect_results.py` 依佇列狀態（`logs/{spath.name}`）產生，重新執行會覆寫。
完成 {done}／{len(rows)} 個步驟。結果組別依階段複製到 `P<n>_<名稱>/`（不含 `*_cache`、`*.npy`、`trace.json`），各階段資料夾的 README.md 列出該階段的結果表。

| 階段 | 指令 | 結果組別 | 狀態 | 執行次數 | log |
|---|---|---|---|---|---|
{chr(10).join(rows)}

Tile 表：{', '.join(tiles) or '—'}（`{PHASE_DIRS["P1"]}/`）。
""")
    print(f"collected into {dest.relative_to(ROOT)}: {len(copied)} groups, {len(tiles)} tile tables, {done}/{len(rows)} steps done")
    print("next: fill in 負責人／執行平台 and 備註 in ENVIRONMENT.md if needed, then git add / commit / push")


if __name__ == "__main__":
    sys.exit(main())
