"""Launch Claude Code headless to drive the pipeline for one episode (the UI's "Run" button).

Uses the user's own Claude Code login/subscription (the `claude` CLI on PATH or ~/.local/bin/claude). The agent only
gets the droid2superdex MCP tools and Read (to look at contact sheets / overlays): no shell, no file edits.
Its stream-json transcript goes to <episode>/logs/agent.jsonl; state.json carries pid and status.
"""
import json, os, re, shutil, signal, subprocess, time
from pathlib import Path
from . import config
from .workspace import Workspace

CLAUDE = os.environ.get('D2S_CLAUDE', shutil.which('claude') or str(Path.home() / '.local/bin/claude'))


def mcp_config(ws: Workspace) -> Path:
    p = ws.path('logs', 'mcp.json')
    sh = str(config.PKG.parent / 'envs/python.sh')
    p.write_text(json.dumps({'mcpServers': {'droid2superdex': {'command': sh, 'args': ['d2s', '-m', 'droid2superdex.mcp_server'],
                                                           'env': {'D2S_ROOT': str(config.ROOT)}}}}, indent=1))
    return p


def prompt(eid: str, extra: str = '') -> str:
    return (f'Run the droid2superdex pipeline end to end for DROID episode {eid}: from the raw video to a tuned, physically '
            f'valid SuperDex asset, following the playbook in your system prompt. Use only the droid2superdex tools (and Read for images). '
            f'Finish with an add_note summarising the final result. {extra}').strip()


def start(eid: str, extra: str = '', model: str = None) -> dict:
    model = model or config.AGENT_MODEL                 # checked before anything is created
    if model not in config.AGENT_MODELS and not model.startswith('claude-'):
        raise ValueError(f'unknown model {model!r}: use one of {sorted(config.AGENT_MODELS)} or a full claude-* model name')
    ws = Workspace(eid)
    st = ws.state().get('agent', {})
    if st.get('status') == 'running' and _alive(st.get('pid')):
        return st
    log = ws.path('logs', 'agent.jsonl')
    cmd = [CLAUDE, '-p', prompt(eid, extra), '--output-format', 'stream-json', '--verbose',
           '--mcp-config', str(mcp_config(ws)), '--strict-mcp-config',
           '--append-system-prompt', (config.PKG / 'PLAYBOOK.md').read_text(),
           '--allowedTools', 'mcp__droid2superdex', 'Read', '--permission-mode', 'dontAsk']
    cmd += ['--model', model]
    p = subprocess.Popen(cmd, stdout=open(log, 'a'), stderr=subprocess.STDOUT, cwd=str(ws.dir), start_new_session=True,
                         env=dict(os.environ, D2S_ROOT=str(config.ROOT)))
    rec = {'status': 'running', 'pid': p.pid, 'started': time.time(), 'log': str(log), 'model': model}
    ws.update(lambda s: s.update(agent=rec)); ws.note(f'Agent run started (Claude Code headless, model {model}).')
    return rec


def _alive(pid):
    if not pid: return False
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)
        if done == pid: return False
    except ChildProcessError:
        pass
    try:
        with open(f'/proc/{pid}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[0] not in ('Z', 'X')
    except OSError:
        return False


def status(eid: str) -> dict:
    try: ws = Workspace(eid, create=False)
    except FileNotFoundError: return {'status': 'none'}
    st = ws.state().get('agent', {})
    if st.get('status') == 'running' and not _alive(st.get('pid')):
        st['status'] = 'finished'; st['ended'] = time.time()
        err = _run_error(ws)
        if err: st['status'] = 'failed'; st['error'] = err
        ws.update(lambda s: s.update(agent=st))
    return st


def _run_error(ws) -> str:
    """Why a finished run failed (e.g. the chosen model's usage limit), from the last result event; '' if it succeeded."""
    p = ws.path('logs', 'agent.jsonl')
    if not p.exists(): return 'the agent exited without writing a log'
    last = None
    for line in p.read_text(errors='replace').splitlines():
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get('type') == 'result': last = ev
    if last is None: return 'the agent exited before finishing (no result event; see logs/agent.jsonl)'
    if last.get('is_error') or last.get('subtype') not in (None, 'success'):
        return str(last.get('result') or last.get('subtype') or 'error')[:2000]
    return ''


def stop(eid: str) -> dict:
    try: ws = Workspace(eid, create=False)
    except FileNotFoundError: return {'status': 'none'}
    st = ws.state().get('agent', {})
    if _alive(st.get('pid')):
        os.killpg(os.getpgid(st['pid']), signal.SIGTERM)
    st['status'] = 'stopped'; ws.update(lambda s: s.update(agent=st)); return st


def transcript(eid: str, since: int = 0, limit: int = 200) -> list:
    """Condensed agent events (assistant text, tool calls, tool results) from the stream-json log."""
    try: p = Workspace(eid, create=False).path('logs', 'agent.jsonl')
    except FileNotFoundError: return []
    if not p.exists(): return []
    out = []
    for n, line in enumerate(p.read_text(errors='replace').splitlines()):
        if n < since: continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        t = ev.get('type')
        if t == 'assistant':
            for c in ev.get('message', {}).get('content', []):
                if c.get('type') == 'text' and c['text'].strip(): out.append({'n': n, 'kind': 'text', 'text': c['text']})
                elif c.get('type') == 'tool_use': out.append({'n': n, 'kind': 'tool', 'tool': re.sub(r'^mcp__droid2s(im|uperdex)__', '', c['name']), 'input': c.get('input')})
        elif t == 'user':
            for c in ev.get('message', {}).get('content', []) if isinstance(ev.get('message', {}).get('content'), list) else []:
                if c.get('type') == 'tool_result':
                    txt = c.get('content'); txt = txt if isinstance(txt, str) else json.dumps(txt)[:2000]
                    out.append({'n': n, 'kind': 'result', 'text': txt[:1500]})
        elif t == 'result':
            out.append({'n': n, 'kind': 'done', 'text': ev.get('result', '')[:4000], 'cost': ev.get('total_cost_usd')})
    return out[-limit:]
