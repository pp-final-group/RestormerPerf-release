"""Queue runner for a shared GPU server: run each step only when one of the chosen GPUs is idle.

  python tools/run_when_idle.py tools/queue_3090.txt --gpus 4 5
  python tools/run_when_idle.py tools/queue_3090.txt --gpus 4 5 --status   # show progress only

* Queue file: one shell command per line; `#` comments and blank lines ignored. Lines starting
  with `[any-gpu]` only need free memory (e.g. correctness checks), not an idle GPU.
* Before each step, polls nvidia-smi every 15 s and starts as soon as a GPU in --gpus has no
  foreign compute process, <= --max-mem MiB used and <= --max-util % utilisation (for --idle-secs
  in a row; default 0 = start on the first idle sample). All timed steps stick to the same GPU.
* While a step runs, samples that GPU every 5 s. As soon as a compute process that is not ours
  appears, the step is KILLED (its partial result folder is kept but not used), the runner waits
  for the GPU to be idle again and reruns that step from its beginning (up to --max-retries).
  Arms inside one step are only comparable when measured in one clean stretch, so a step is
  always rerun whole; already completed steps are never rerun.
* Progress is kept in optimization_results/queue_runs/<queue>.state.json, keyed by command text, so
  rerunning resumes with the first not-completed step even after the queue file is edited. Logs: optimization_results/queue_runs/<queue>.logs/<NN>.log.
* Sets CUDA_DEVICE_ORDER=PCI_BUS_ID so CUDA device numbers match nvidia-smi indices, and
  TORCHINDUCTOR_COMPILE_THREADS (default 8) to stay under the meow per-user CPU limit (1600 %).
"""
import argparse
import datetime
import json
import os
import pathlib
import signal
import subprocess
import sys
import time


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def smi(query, gpu, kind="gpu"):
    flag = "--query-gpu" if kind == "gpu" else "--query-compute-apps"
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), f"{flag}={query}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30).stdout
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def descendants(pid):
    try:
        out = subprocess.run(["ps", "-e", "-o", "pid=,ppid="], capture_output=True, text=True).stdout
    except OSError:
        return {pid}
    children = {}
    for line in out.splitlines():
        p, pp = map(int, line.split())
        children.setdefault(pp, []).append(p)
    seen, stack = set(), [pid]
    while stack:
        p = stack.pop()
        if p not in seen:
            seen.add(p)
            stack.extend(children.get(p, []))
    return seen


def foreign_pids(gpu, ours):
    return [int(r[0]) for r in smi("pid", gpu, "apps") if r and r[0].isdigit() and int(r[0]) not in ours]


def gpu_state(gpu):
    mem, util = smi("memory.used,utilization.gpu", gpu)[0]
    return int(mem), int(util)


def wait_for_gpu(gpus, args, any_gpu):
    if args.dedicated:   # Colab: the VM's GPU is ours alone, no other users to wait for
        return gpus[0]
    streak = {g: 0 for g in gpus}
    last_print = 0
    while True:
        for g in gpus:
            try:
                mem, util = gpu_state(g)
                foreign = foreign_pids(g, {os.getpid()})
            except Exception as e:  # nvidia-smi hiccup
                print(f"[{now()}] nvidia-smi error on GPU {g}: {e}", flush=True)
                continue
            if any_gpu:
                free = int(smi("memory.total", g)[0][0]) - mem
                ok = free >= args.min_free
            else:
                ok = not foreign and mem <= args.max_mem and util <= args.max_util
            if ok and not any_gpu and streak[g] < args.idle_secs:
                streak[g] += 15
                continue
            if not ok:
                streak[g] = 0
            if ok and (any_gpu or streak[g] >= args.idle_secs):
                return g
        if time.time() - last_print > 300:
            desc = ", ".join(f"GPU{g}: {gpu_state(g)[0]} MiB/{gpu_state(g)[1]}%" for g in gpus)
            print(f"[{now()}] waiting for idle GPU ({desc})", flush=True)
            last_print = time.time()
        time.sleep(15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queue")
    ap.add_argument("--gpus", nargs="+", type=int, required=True)
    ap.add_argument("--idle-secs", type=int, default=0, help="extra idle seconds required before starting")
    ap.add_argument("--max-retries", type=int, default=0,
                    help="max attempts of a step interrupted by another job (0 = retry forever, default)")
    ap.add_argument("--max-mem", type=int, default=600, help="MiB already used on an 'idle' GPU")
    ap.add_argument("--max-util", type=int, default=5)
    ap.add_argument("--min-free", type=int, default=16000, help="MiB free needed for [any-gpu] steps")
    ap.add_argument("--no-stick", action="store_true",
                    help="each timed step may use any idle GPU in --gpus (every step has its own Eager arm, so "
                         "within-step ratios stay valid; the card used is recorded per step)")
    ap.add_argument("--compile-threads", type=int, default=8,
                    help="TORCHINDUCTOR_COMPILE_THREADS for every step (CSIE meow rule: <= 1600 %% CPU per user)")
    ap.add_argument("--dedicated", action="store_true",
                    help="the GPU is not shared (Colab): start at once and skip the foreign-process guard. "
                         "Inside a container nvidia-smi can report our own processes under host PIDs, "
                         "which the guard would mistake for another user's job")
    ap.add_argument("--after-step", metavar="CMD",
                    help="shell command run after every finished step (completed or failed), e.g. a sync to "
                         "Google Drive so a recycled Colab VM loses at most the step in progress")
    ap.add_argument("--keep-going", action="store_true",
                    help="after a failed step continue with the next one instead of stopping the queue "
                         "(unattended Colab runs); failed steps stay marked 'failed' and are retried next run")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--mark-done", type=int, metavar="N",
                    help="mark step N completed (only after finishing it by hand, e.g. offline backfill) and exit")
    args = ap.parse_args()

    qpath = pathlib.Path(args.queue).resolve()
    steps = [l.strip() for l in qpath.read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
    rundir = pathlib.Path("optimization_results") / "queue_runs"   # results dir
    rundir.mkdir(parents=True, exist_ok=True)
    spath = rundir / f"{qpath.stem}.state.json"
    state = json.loads(spath.read_text()) if spath.exists() else {"gpu": None, "steps": {}}
    logdir = rundir / f"{qpath.stem}.logs"
    logdir.mkdir(exist_ok=True)
    save = lambda: spath.write_text(json.dumps(state, indent=1, ensure_ascii=False))

    def entry(cmd):
        # state is keyed by the command text, so the queue file can be reordered or extended safely;
        # old index-keyed entries are matched through their stored "cmd" field.
        shell = cmd[len("[any-gpu]"):].strip() if cmd.startswith("[any-gpu]") else cmd
        if cmd in state["steps"]:
            return state["steps"][cmd]
        for st in state["steps"].values():
            if st.get("cmd") == shell:
                return st
        return {}

    def after_step():
        if args.after_step:
            r = subprocess.run(args.after_step, shell=True)
            if r.returncode != 0:
                print(f"[{now()}] warning: --after-step exited {r.returncode}", flush=True)

    def show():
        for i, cmd in enumerate(steps):
            st = entry(cmd)
            gpu = f"GPU{st['gpu']}" if st.get("gpu") is not None else ""
            print(f"{i:02d} {st.get('status', 'pending'):>13} {gpu:>5}  {cmd}")
    if args.status:
        show()
        return
    if args.mark_done is not None:
        cmd = steps[args.mark_done]
        st = dict(entry(cmd))
        st.update(status="completed", marked_done_by_hand=now())
        state["steps"][cmd] = st
        save()
        show()
        return

    for i, cmd in enumerate(steps):
        st = entry(cmd)
        if st.get("status") == "completed":
            continue
        any_gpu = cmd.startswith("[any-gpu]")
        shell = cmd[len("[any-gpu]"):].strip() if any_gpu else cmd
        attempt = st.get("attempts", 0)
        while True:
            gpus = [state["gpu"]] if (state["gpu"] is not None and not any_gpu and not args.no_stick) else args.gpus
            print(f"\n[{now()}] step {i:02d} (attempt {attempt + 1}): {shell}\n"
                  f"  waiting for {'free memory' if any_gpu else 'an idle GPU'} on {gpus}", flush=True)
            g = wait_for_gpu(gpus, args, any_gpu)
            if not any_gpu and state["gpu"] is None:
                state["gpu"] = g
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(g))
            # CSIE workstation rule: <= 1600 % CPU per user on meow*. Inductor otherwise spawns ~32
            # parallel compile workers on a 48-core host. Only affects compile time, not steady state.
            env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", str(args.compile_threads))
            log = logdir / f"{i:02d}.log"
            attempt += 1
            st = {"cmd": shell, "gpu": g, "started": now(), "status": "running", "attempts": attempt,
                  "interrupted_by": st.get("interrupted_by", [])}
            state["steps"][cmd] = st
            save()
            print(f"[{now()}] start on GPU {g}; log {log}", flush=True)
            killed = None
            with open(log, "a") as fh:
                fh.write(f"\n# {now()} GPU {g} attempt {attempt}: {shell}\n")
                fh.flush()
                p = subprocess.Popen(shell, shell=True, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                     start_new_session=True)
                while p.poll() is None:
                    time.sleep(5)
                    if any_gpu or args.dedicated:
                        continue
                    try:
                        bad = foreign_pids(g, descendants(p.pid) | {os.getpid()})
                    except Exception:
                        bad = []
                    if bad:
                        killed = bad
                        print(f"[{now()}] !! foreign process {bad} on GPU {g}: stopping step {i:02d}", flush=True)
                        fh.write(f"\n# {now()} KILLED: foreign process {bad} appeared on GPU {g}\n")
                        fh.flush()
                        try:
                            os.killpg(p.pid, signal.SIGTERM)
                            p.wait(timeout=60)
                        except Exception:
                            os.killpg(p.pid, signal.SIGKILL)
                            p.wait()
                        break
            st["finished"] = now()
            st["returncode"] = p.returncode
            if killed:
                st["status"] = "interrupted"
                st["interrupted_by"].append({"at": now(), "pids": killed})
                save()
                if args.max_retries and attempt >= args.max_retries:
                    print(f"[{now()}] step {i:02d} interrupted {attempt} times; giving up. Stopping queue.", flush=True)
                    show()
                    sys.exit(1)
                time.sleep(30)   # let the other job settle before polling again
                continue
            if p.returncode != 0:
                st["status"] = "failed"
                save()
                after_step()
                if args.keep_going:
                    print(f"[{now()}] step {i:02d} FAILED (rc={p.returncode}); see {log}. Continuing (--keep-going).", flush=True)
                    break
                print(f"[{now()}] step {i:02d} FAILED (rc={p.returncode}); see {log}. Stopping queue.", flush=True)
                show()
                sys.exit(1)
            st["status"] = "completed"
            save()
            after_step()
            print(f"[{now()}] step {i:02d} completed (attempt {attempt})", flush=True)
            break
    print(f"\n[{now()}] queue finished")
    show()


if __name__ == "__main__":
    main()
