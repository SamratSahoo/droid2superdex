"""Run pipeline work locally or on Slurm and track it in the episode state.

Rules (from the cluster owner): CPU-only jobs never go to iliad-hgx-1; GPU jobs request --gres=gpu:1.
"""
import json, os, shlex, subprocess, time
from pathlib import Path
from . import config
from .workspace import Workspace


def sbatch(cmd: str, name: str, log: Path, cpus=8, mem='32G', hours=12, gpu=False, env: dict = None, cpu_bound=None) -> str:
    """cpu_bound: keep the job off the hgx node (the rule there is no CPU-only work). Defaults to `not gpu`; trials ask for
    a GPU only to render the score, but spend ~1.5 h simulating on CPU, so they pass cpu_bound=True."""
    args = ['sbatch', '--parsable', '-A', config.SLURM_ACCOUNT, '-p', config.SLURM_PARTITION, '-c', str(cpus), f'--mem={mem}',
            '-t', f'{hours}:00:00', '-J', name, '-o', str(log)]
    if gpu:
        args += ['--gres=gpu:1']
    if (not gpu) if cpu_bound is None else cpu_bound:
        args += [f'--exclude={config.SLURM_CPU_EXCLUDE}']
    exports = ' '.join(f'{k}={shlex.quote(str(v))}' for k, v in (env or {}).items())
    args += ['--wrap', f'{exports} {cmd}'.strip()]
    out = subprocess.run(args, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(out.stderr.strip())
    return out.stdout.strip().split(';')[0]


def local(cmd: str, log: Path, env: dict = None) -> int:
    e = dict(os.environ, **{k: str(v) for k, v in (env or {}).items()})
    p = subprocess.Popen(cmd, shell=True, stdout=open(log, 'w'), stderr=subprocess.STDOUT, env=e, start_new_session=True)
    return p.pid


def submit(ws: Workspace, kind: str, cmd: str, name: str, where='slurm', **kw) -> dict:
    log = ws.path('logs', f'{name}.log')
    if where == 'slurm':
        jid = sbatch(cmd, f'd2s_{name}', log, **kw); rec = {'name': name, 'kind': kind, 'slurm': jid, 'log': str(log), 't': time.time()}
    else:
        pid = local(cmd, log, env=kw.get('env')); rec = {'name': name, 'kind': kind, 'pid': pid, 'log': str(log), 't': time.time()}
    ws.update(lambda s: s.setdefault('jobs', []).append(rec))
    return rec


def status(rec: dict) -> str:
    if 'slurm' in rec:
        q = subprocess.run(['squeue', '-h', '-j', rec['slurm'], '-o', '%T'], capture_output=True, text=True).stdout.strip()
        if q: return q.lower()
        a = subprocess.run(['sacct', '-n', '-X', '-j', rec['slurm'], '-o', 'State'], capture_output=True, text=True).stdout.split()
        return (a[0].lower() if a else 'unknown')
    pid = rec['pid']
    try:   # reap it if we are the parent (otherwise a finished child lingers as a zombie)
        done, _ = os.waitpid(pid, os.WNOHANG)
        if done == pid: return 'finished'
    except ChildProcessError:
        pass
    try:
        with open(f'/proc/{pid}/stat') as f:
            if f.read().rsplit(')', 1)[1].split()[0] in ('Z', 'X'): return 'finished'
        return 'running'
    except OSError:
        return 'finished'


def job_table(ws: Workspace) -> list:
    return [dict(r, status=status(r)) for r in ws.state().get('jobs', [])]


def wait(ws: Workspace, names: list, poll=30, timeout_h=12) -> dict:
    """Block until the named jobs leave the queue / exit. Returns {name: final status}."""
    t0 = time.time(); done = {}
    while time.time() - t0 < timeout_h * 3600:
        for r in ws.state().get('jobs', []):
            if r['name'] in names and r['name'] not in done:
                st = status(r)
                if st not in ('pending', 'running', 'configuring', 'completing'): done[r['name']] = st
        if len(done) == len(names): return done
        time.sleep(poll)
    return done
