#!/usr/bin/env python3
"""Create one timestamped, reproducible model-forward performance + correctness experiment.

All outputs go only to optimization_results/YYYYMMDD-HHMM/NAME/...;
optimization_reference remains read-only. No optimization is enabled unless
--backend custom --adapter ... is explicitly selected.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'/'baseline'))
from common import dump_json,sha256_file,preprocess_manifest,subset_fingerprint


def cmd_text(command: list[str], timeout=30):
    try:
        run=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=timeout,check=False)
        return {'command':command,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr}
    except Exception as exc:
        return {'command':command,'error':str(exc)}


def prepare_experiment_folder(label: str, base: Path|None=None):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',label):
        raise ValueError('Name accepts only letters, digits, underscore and hyphen')
    if base is None:
        base=ROOT/'optimization_results'/datetime.now().astimezone().strftime('%Y%m%d-%H%M')
    else:
        base=Path(base).resolve()
        if base.parent!=(ROOT/'optimization_results').resolve():
            raise ValueError('--group-root must be an immediate child of optimization_results/')
    base.mkdir(parents=True,exist_ok=True)
    folder=base/label
    if folder.exists():
        raise FileExistsError(f'Existing experiment: {folder}; use a unique --name, never overwrite.')
    folder.mkdir()
    return folder


def provenance(folder: Path,a,arch: Path,weights: Path,pairs_root: Path):
    info=folder/'reproducibility'; info.mkdir()
    info_cmds = {
        'git_commit': ['git','rev-parse','HEAD'],
        'git_status': ['git','status','--short'],
        'git_diff': ['git','diff','--binary'],
        'git_staged_diff': ['git','diff','--cached','--binary'],
        'nvidia_smi': ['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total,compute_cap','--format=csv'],
        'python_version': [sys.executable,'--version'],
        'pip_freeze': [sys.executable,'-m','pip','freeze'],
    }
    for key,command in info_cmds.items():
        result=cmd_text(command)
        (info/(key+'.json')).write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    hashed={}
    for name,path in {
        'arch':arch,'weights':weights,'evaluate':ROOT/'tools/baseline/evaluate.py',
        'shared_utils':ROOT/'tools/baseline/common.py','runner':ROOT/'scripts/run_experiment.py',
        'adapter':Path(a.adapter).resolve() if a.adapter else None,
    }.items():
        if path and path.is_file(): hashed[name]={'path':str(path),'sha256':sha256_file(path)}
    subsets={}
    for size in a.sizes:
        manifest=preprocess_manifest(pairs_root/f'gopro_{size}')
        subsets[str(size)]={'fingerprint':subset_fingerprint(manifest),'manifest_sha256':sha256_file(pairs_root/f'gopro_{size}'/'manifest.json')}
        shutil.copy2(pairs_root/f'gopro_{size}'/'manifest.json',info/f'gopro_{size}_manifest.json')
    # Preserve the actual untracked/modified optimization implementation. A git diff alone
    # cannot capture new files that Codex created and has not added to Git.
    snap=info/'optimizations_snapshot'
    for src in sorted((ROOT/'optimizations').rglob('*')):
        if not src.is_file() or src.suffix.lower() not in {'.py','.cu','.cuh','.h','.hpp','.cpp','.triton','.md','.json','.toml'}:
            continue
        if src.stat().st_size > 50*1024*1024:
            raise ValueError(f'Optimization source unexpectedly large (cannot snapshot safely): {src}')
        dst=snap/src.relative_to(ROOT/'optimizations')
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dst)
        hashed['optimization:'+src.relative_to(ROOT/'optimizations').as_posix()]={'path':str(src),'sha256':sha256_file(src)}
    dump_json(info/'environment.json',{'timestamp':datetime.now().astimezone().isoformat(),
        'python':sys.version,'executable':sys.executable,'platform':platform.platform(),
        'cwd':str(ROOT),'arguments':vars(a),'source_file_sha256':hashed,'datasets':subsets})


def run_and_log(command:list[str], log:Path):
    with log.open('w',encoding='utf-8') as fp:
        fp.write('$ '+shlex.join(command)+'\n');fp.flush()
        with subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,bufsize=1) as proc:
            for line in proc.stdout:
                fp.write(line);fp.flush()
                print(line,end='',flush=True)
            result=proc.wait()
        fp.write(f'EXIT_CODE={result}\n')
    if result:
        raise subprocess.CalledProcessError(result,command)


def run(a):
    arch=(ROOT/a.arch).resolve();weights=(ROOT/a.weights).resolve();pairs_root=(ROOT/a.pairs_root).resolve()
    if not arch.is_file() or not weights.is_file():
        raise FileNotFoundError(f'Official arch/checkpoint not found: {arch}, {weights}')
    for size in a.sizes:
        if not (pairs_root/f'gopro_{size}'/'manifest.json').is_file():
            raise FileNotFoundError(f'Missing fixed subset: {pairs_root}/gopro_{size}/manifest.json. Run scripts/initialize_reference.sh')
        reference=ROOT/a.reference_root/f'eager_outputs'/f'gopro_{size}'/f'eager_{a.precision}'
        if not (reference/'summary.json').is_file():
            raise FileNotFoundError(f'Missing immutable Eager reference for {a.precision} {size}: {reference}. Run scripts/initialize_reference.sh')
    if a.backend=='custom' and not a.adapter:
        raise ValueError('--backend custom requires --adapter path/to/file.py:function')
    if a.adapter and a.backend!='custom':
        raise ValueError('--adapter is only used with --backend custom')
    folder=prepare_experiment_folder(a.name,a.group_root)
    provenance(folder,a,arch,weights,pairs_root)
    dump_json(folder/'experiment_config.json',vars(a))
    commands=[]
    try:
        for size in a.sizes:
            size_folder=folder/f'gopro_{size}'
            reference=ROOT/a.reference_root/'eager_outputs'/f'gopro_{size}'/f'eager_{a.precision}'
            command=[sys.executable,str(ROOT/'tools/baseline/evaluate.py'),
                     '--arch',str(arch),'--weights',str(weights),
                     '--pairs',str(pairs_root/f'gopro_{size}'),
                     '--out',str(size_folder),'--precision',a.precision,
                     '--backend',a.backend,'--compare',str(reference),
                     '--warmup',str(a.warmup),'--iters',str(a.iters),
                     '--repeats',str(a.repeats),'--timing-images',str(a.timing_images),'--seed',str(a.seed),
                     '--compile-mode',a.compile_mode]
            if a.backend=='custom':command += ['--adapter',a.adapter]
            if a.save_predictions:command.append('--save-predictions')
            if a.timing_details:command.append('--timing-details')
            if a.cudnn_benchmark:command.append('--cudnn-benchmark')
            if a.tf32:command.append('--tf32')
            commands.append(command)
            run_and_log(command,folder/f'gopro_{size}.log')
            if a.profile_torch and size in a.profile_sizes:
                pcommand=[sys.executable,str(ROOT/'tools/baseline/profile_torch.py'),
                          '--arch',str(arch),'--weights',str(weights),
                          '--pairs',str(pairs_root/f'gopro_{size}'),
                          '--out',str(folder/f'profile_torch_{size}'),
                          '--precision',a.precision,'--backend',a.backend,
                          '--compile-mode',a.compile_mode, '--warmup',str(a.warmup),
                          '--steps',str(a.profile_steps)]
                if a.backend=='custom':pcommand += ['--adapter',a.adapter]
                commands.append(pcommand)
                run_and_log(pcommand,folder/f'profile_torch_{size}.log')
        lines=['#!/usr/bin/env bash','set -euo pipefail','cd '+shlex.quote(str(ROOT))]
        lines.extend(shlex.join(cmd) for cmd in commands)
        # Audit: original immutable commands target this folder and are not intended for replay.
        (folder/'audit_commands.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        # Executable reproduction: re-run the *experiment configuration* into a NEW timestamp folder.
        replay=[sys.executable,'scripts/run_experiment.py','--name',a.name+'_replay',
                '--arch',str(a.arch),'--weights',str(a.weights),
                '--pairs-root',str(a.pairs_root),'--reference-root',str(a.reference_root),
                '--sizes',*[str(s) for s in a.sizes], '--backend',a.backend,
                '--precision',a.precision,'--compile-mode',a.compile_mode,
                '--warmup',str(a.warmup),'--iters',str(a.iters),
                '--repeats',str(a.repeats),'--timing-images',str(a.timing_images),'--seed',str(a.seed)]
        if a.adapter:replay.extend(['--adapter',a.adapter])
        if a.save_predictions:replay.append('--save-predictions')
        if a.timing_details:replay.append('--timing-details')
        if a.cudnn_benchmark:replay.append('--cudnn-benchmark')
        if a.tf32:replay.append('--tf32')
        if a.profile_torch:replay.extend(['--profile-torch','--profile-sizes',*[str(s) for s in a.profile_sizes],
                                          '--profile-steps',str(a.profile_steps)])
        script='#!/usr/bin/env bash\nset -euo pipefail\ncd "$(dirname "${BASH_SOURCE[0]}")/../../.."\n'+ \
            shlex.join(replay).replace(shlex.quote(a.name+'_replay'), '"'+a.name+'_replay_$(date +%s)"',1)+'\n'
        (folder/'reproduce_experiment.sh').write_text(script,encoding='utf-8')
        (folder/'reproduce_experiment.sh').chmod(0o755)
        dump_json(folder/'status.json',{'status':'completed','finished_at':datetime.now().astimezone().isoformat(),
                                        'command_count':len(commands)})
        print(f'\n[completed] Experiment saved to {folder}')
        return folder
    except Exception as exc:
        (folder/'audit_commands.txt').write_text('\n'.join(shlex.join(cmd) for cmd in commands)+'\n',encoding='utf-8')
        dump_json(folder/'status.json',{'status':'failed','error':str(exc),'traceback':traceback.format_exc()})
        raise


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True)
    p.add_argument('--arch',type=Path,default=Path('basicsr/models/archs/restormer_arch.py'))
    p.add_argument('--weights',type=Path,default=Path('optimization_reference/checkpoints/motion_deblurring.pth'))
    p.add_argument('--pairs-root',type=Path,default=Path('optimization_reference/datasets'))
    p.add_argument('--reference-root',type=Path,default=Path('optimization_reference'))
    p.add_argument('--group-root',type=Path,default=None,help='Optional explicit optimization_results/YYYYMMDD-HHMM group')
    p.add_argument('--sizes',nargs='+',type=int,default=[256,512,1024])
    p.add_argument('--backend',choices=['eager','inductor','custom'],default='eager')
    p.add_argument('--adapter',default=None,help='For backend=custom: optimizations/X.py:build_optimized')
    p.add_argument('--precision',choices=['fp32','fp16','bf16'],default='fp16')
    p.add_argument('--compile-mode',choices=['default','reduce-overhead','max-autotune'],default='default')
    p.add_argument('--warmup',type=int,default=15)
    p.add_argument('--iters',type=int,default=50)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--timing-images',type=int,default=2,help='Number of fixed pairs timed per resolution; all pairs still checked for quality')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--cudnn-benchmark',action='store_true')
    p.add_argument('--tf32',action='store_true')
    p.add_argument('--profile-torch',action='store_true')
    p.add_argument('--save-predictions',action='store_true',help='Export raw float32 NPYs for offline fidelity metrics')
    p.add_argument('--timing-details',action='store_true',help='Save raw event/host samples and peak reserved MiB')
    p.add_argument('--profile-sizes',nargs='+',type=int,default=[512])
    p.add_argument('--profile-steps',type=int,default=10)
    return p

if __name__=='__main__':run(parser().parse_args())
