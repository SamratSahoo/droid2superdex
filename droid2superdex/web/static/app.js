// droid2superdex UI
{
const $ = (s, r = document) => r.querySelector(s);
const api = (p, o) => fetch(p, o).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); });
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const STAGES = ['fetch', 'frames', 'segment', 'calibrate', 'build', 'baseline', 'tune', 'validate', 'render'];
const fmt = (x, d = 3) => x == null || Number.isNaN(+x) ? '–' : (+x).toFixed(d);
let current = null, poll = null, tsince = 0, selected = new Set(), tl = null, lastState = null;

// ------------------------------------------------------------ search + batch
$('#search-form').onsubmit = async e => {
  e.preventDefault();
  const q = $('#q').value.trim(); if (!q) return;
  $('#results-sec').hidden = false;
  const box = $('#search-results'); box.innerHTML = '<p class="dim">Searching the DROID annotations…</p>';
  let res = [];
  try { res = await api(`/api/search?q=${encodeURIComponent(q)}&exclude=${encodeURIComponent($('#ex').value)}`); }
  catch { box.innerHTML = '<p class="dim">Search failed. Is the server reachable?</p>'; return; }
  box.innerHTML = res.length ? '' : '<p class="dim">No episodes match. Try fewer words.</p>';
  for (const r of res) {
    const d = document.createElement('div'); d.className = 'card pick';
    d.innerHTML = `<input type="checkbox" aria-label="Select episode"><span><span class="t">${esc(r.instructions[0])}</span><span class="id">${esc(r.episode)}</span></span>`;
    const cb = d.querySelector('input');
    cb.onchange = () => { cb.checked ? selected.add(r.episode) : selected.delete(r.episode); updateSel(); };
    d.querySelector('span').onclick = () => { box.querySelectorAll('.pick.active').forEach(x => x.classList.remove('active')); d.classList.add('active'); showPreview(r.episode); };
    box.appendChild(d);
  }
};
// ------------------------------------------------------------ preview (before adding to the library)
async function showPreview(eid) {
  current = null; clearInterval(poll);   // a preview is not a library episode: nothing polls it, nothing is created
  const det = $('#detail'), u = encodeURIComponent(eid);
  det.innerHTML = `<section class="preview"><div class="head"><div class="title"><h1>Loading preview…</h1><p class="ep-meta"><span class="ep-id mono">${esc(eid)}</span></p></div></div>
    <p class="dim">Reading the three camera videos from DROID's bucket (a few seconds the first time).</p></section>`;
  let d; try { d = await (await fetch(`/api/preview/${u}`)).json(); } catch (e) { d = { detail: String(e) }; }
  if (!d || !d.sheets) { det.innerHTML = errorBox('Preview failed', (d && d.detail) || 'unknown error'); return; }
  const cams = { ext1: 'Exterior camera 1', ext2: 'Exterior camera 2', wrist: 'Wrist camera' };
  det.innerHTML = `<section class="preview">
    <div class="head"><div class="title"><h1>${esc(d.instructions[0] || 'DROID episode')}</h1>
      <p class="ep-meta"><span class="ep-id mono">${esc(eid)}</span><span>${esc([d.success ? 'success' : 'failure', d.frames ? d.frames + ' frames' : '', d.building || ''].filter(Boolean).join('  ·  '))}</span></p>
      <p class="ep-task">${d.recorded_task ? 'Recorded task: ' + esc(d.recorded_task) : ''}</p></div>
      <div class="actions">${d.in_library ? '<button class="open-lib">Open in library</button>' : '<button class="add">Add to library</button>'}<select class="model-pick pv-model" title="Claude model that runs the pipeline agent" aria-label="Model"><option value="opus" selected>Opus</option><option value="fable">Fable</option></select><button class="run-pv primary">Run pipeline</button></div></div>
    ${d.instructions.length > 1 ? `<p class="hint">Also annotated as: ${d.instructions.slice(1).map(esc).join(' · ')}</p>` : ''}
    <div class="pv-strips">${Object.entries(d.sheets).map(([c, url]) => `<figure class="pv"><a href="${esc(url)}" target="_blank" rel="noopener"><img src="${esc(url)}" alt="${esc(cams[c] || c)} frames"></a><figcaption>${esc(cams[c] || c)}: 8 evenly spaced frames</figcaption></figure>`).join('')}</div>
  </section>`;
  const add = async () => { await api(`/api/episode/${u}/add`, { method: 'POST' }); loadWorkspaces(); };
  $('.add', det)?.addEventListener('click', async () => { await add(); open(eid); });
  $('.open-lib', det)?.addEventListener('click', () => open(eid));
  $('.run-pv', det).onclick = async () => {
    const extra = prompt('Optional extra instructions for this run (leave empty for the standard playbook):', ''); if (extra === null) return;
    await api(`/api/episode/${u}/run`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ instructions: extra, model: $('.pv-model', det)?.value || 'opus' }) });
    open(eid);
  };
}

$('#close-results').onclick = () => { $('#results-sec').hidden = true; };
function updateSel() {
  $('#run-selected').disabled = !selected.size;
  $('#sel-count').textContent = selected.size ? `${selected.size} selected` : 'Tick episodes to run several at once';
}
$('#run-selected').onclick = async () => {
  if (!confirm(`Start the pipeline on ${selected.size} episode(s)? Each run uses your Claude Code session and Slurm CPU jobs.`)) return;
  await api('/api/batch', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ episodes: [...selected], model: $('.batch-model').value }) });
  selected.clear(); updateSel(); loadWorkspaces();
};

// ------------------------------------------------------------ library
async function loadWorkspaces() {
  let eps = []; try { eps = await api('/api/episodes'); } catch { return; }
  const box = $('#workspaces'); box.innerHTML = ''; $('#ws-count').textContent = eps.length ? `${eps.length}` : '';
  if (!eps.length) box.innerHTML = '<p class="dim">No episodes yet. Search above to start one.</p>';
  for (const e of eps) {
    const b = document.createElement('button'); b.className = 'card' + (e.episode === current ? ' active' : '');
    const pips = STAGES.map(k => `<i class="${esc(e.stages[k] || '')}"></i>`).join('');
    const right = e.agent === 'running' ? '<span class="badge live">running</span>'
      : (e.best && e.best.tuned_score != null ? `<span class="badge">IoU ${fmt(e.best.tuned_score, 2)}</span>` : '');
    b.innerHTML = `<span class="t">${esc(e.instructions || 'DROID episode')}</span><span class="id">${esc(e.episode)}</span><span class="row"><span class="pips">${pips}</span>${right}</span>`;
    b.onclick = () => open(e.episode);
    const w = document.createElement('div'); w.className = 'card-wrap'; w.appendChild(b);
    const d = document.createElement('button'); d.className = 'del'; d.type = 'button'; d.textContent = 'Delete';
    d.title = 'Remove this episode (its workspace moves to the trash folder)'; d.onclick = ev => { ev.stopPropagation(); deleteEpisode(e); };
    w.appendChild(d); box.appendChild(w);
  }
}

async function deleteEpisode(e) {
  if (!confirm(`Delete this episode from the library?\n\n${e.instructions || ''}\n${e.episode}\n\nIts workspace (videos, masks, trials) moves to the trash folder under the droid2superdex root, so it can be restored.`)) return;
  const r = await fetch(`/api/episode/${encodeURIComponent(e.episode)}`, { method: 'DELETE' });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) { alert('Could not delete: ' + (j.detail || r.statusText)); return; }
  if (current === e.episode) { current = null; clearInterval(poll); $('#detail').innerHTML = '<div class="empty"><h1>Episode deleted</h1><p>Moved to ' + esc(j.moved_to || 'the trash folder') + '.</p></div>'; }
  loadWorkspaces();
}

// ------------------------------------------------------------ episode
async function open(eid) {
  current = eid; tsince = 0; tl = null; lastState = null; selStage = null; stageKey = '';
  const det = $('#detail'); det.innerHTML = ''; det.appendChild($('#tpl-detail').content.cloneNode(true));
  $('.ep-id', det).textContent = eid; $('.ep-title', det).textContent = 'Loading…';
  $('.viewer', det).href = `/viewer/${encodeURIComponent(eid)}`;
  $('.run', det).onclick = async () => {
    const extra = prompt('Optional extra instructions for this run (leave empty for the standard playbook):', '');
    if (extra === null) return;
    await api(`/api/episode/${encodeURIComponent(eid)}/run`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ instructions: extra, model: $('.run-model', det).value }) });
    refresh();
  };
  $('.stop', det).onclick = async () => { if (confirm('Stop the agent? Jobs already on Slurm keep running.')) { await api(`/api/episode/${encodeURIComponent(eid)}/stop`, { method: 'POST' }); refresh(); } };
  setupVideos(det);
  clearInterval(poll); poll = setInterval(refresh, 6000);
  await refresh(); loadTimeline(eid); loadProbes(eid); loadWorkspaces();
  window.scrollTo(0, 0);
}

const vids = () => [...document.querySelectorAll('#detail video')];
const lead = () => vids().find(v => v.src && v.duration) || null;
function setupVideos(det) {
  const btn = $('.play', det);
  btn.onclick = () => { const L = lead(); if (!L) return; const play = L.paused; vids().forEach(v => { if (v.src) play ? v.play() : v.pause(); }); btn.textContent = play ? 'Pause' : 'Play'; };
  const tick = () => { const L = lead(); if (L) { $('.clock', det).textContent = L.currentTime.toFixed(1) + ' s'; drawPlayhead(L.currentTime / L.duration); } requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
  vids().forEach(v => v.onended = () => { btn.textContent = 'Play'; });
}
function seek(frac) {
  vids().forEach(v => { if (v.src && v.duration) v.currentTime = Math.max(0, Math.min(v.duration - 0.01, frac * v.duration)); });
}

// ------------------------------------------------------------ timeline (per-frame IoU, phases, gripper, playhead)
async function loadTimeline(eid) {
  let d; try { d = await api(`/api/episode/${encodeURIComponent(eid)}/timeline`); } catch { return; }
  if (eid !== current) return;
  tl = d; const box = $('#detail .timeline'); if (!box) return;
  box.onclick = e => { const r = box.getBoundingClientRect(); const M = 44; seek(Math.max(0, (e.clientX - r.left - M) / (r.width - M - 10))); };
  const draw = () => drawTimeline(box);
  new ResizeObserver(draw).observe(box); draw();
}
function drawTimeline(box) {
  const W = box.clientWidth, H = box.clientHeight, ML = 44, MR = 10, MT = 22, MB = 22, n = tl && tl.n || 1;
  const X = f => ML + (W - ML - MR) * f / Math.max(1, n - 1), Y = v => MT + (H - MT - MB) * (1 - v);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Silhouette IoU per frame">`;
  const ph = (tl && tl.phases) || [];
  ph.forEach(([name, a, b], i) => {
    if (b <= a) return;
    if (i % 2) s += `<rect x="${X(a)}" y="${MT}" width="${X(b) - X(a)}" height="${H - MT - MB}" fill="var(--zone)" opacity=".6"/>`;
    s += `<text x="${X(a) + 4}" y="${MT - 7}">${esc(name)}</text>`;
  });
  const g = (tl && tl.gripper) || [];
  if (g.length) { let d = ''; g.forEach((v, i) => { d += `${i ? 'L' : 'M'}${X(i).toFixed(1)},${(H - MB + 1 - 8 * Math.min(1, v)).toFixed(1)}`; }); s += `<path d="${d}" fill="none" stroke="var(--grey)" stroke-width="1.2" opacity=".8"/>`; }
  for (const v of [0, .5, 1]) s += `<line x1="${ML}" x2="${W - MR}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${ML - 8}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`;
  const path = (pts, col, w) => pts.length ? `<path d="${pts.map((p, i) => (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ',' + Y(p[1]).toFixed(1)).join('')}" fill="none" stroke="${col}" stroke-width="${w}" stroke-linejoin="round"/>` : '';
  const S = (tl && tl.series) || {};
  s += path(S.untuned || [], 'var(--grey)', 2) + path(S.tuned || [], 'var(--cobalt-ink)', 2.6);
  if (!S.tuned && !S.untuned) s += `<text x="${(W + ML) / 2}" y="${H / 2}" text-anchor="middle">Per-frame match appears here after the tuned and untuned runs</text>`;
  if (tl && tl.t) { const T = tl.t[tl.t.length - 1]; for (let k = 0; k <= T; k += (W < 520 ? 10 : 5)) s += `<text x="${X(k / T * (n - 1))}" y="${H - 5}" text-anchor="middle">${k} s</text>`; }
  s += `<line class="ph" x1="${ML}" x2="${ML}" y1="${MT - 2}" y2="${H - MB}" stroke="var(--ink)" stroke-width="1.5"/></svg>`;
  box.innerHTML = s; box.dataset.ml = ML; box.dataset.mr = MR;
}
function drawPlayhead(frac) {
  const box = $('#detail .timeline'); const ln = box && box.querySelector('line.ph'); if (!ln || !isFinite(frac)) return;
  const W = box.clientWidth, x = 44 + (W - 54) * frac; ln.setAttribute('x1', x); ln.setAttribute('x2', x);
}

// ------------------------------------------------------------ stage results
let trialSort = 'rank';
let selStage = null, stageKey = '';
async function loadStage(eid) {
  const stage = selStage; let d;
  try { d = await api(`/api/episode/${encodeURIComponent(eid)}/stage/${stage}`); } catch { return; }
  if (eid !== current || stage !== selStage) return;
  const key = JSON.stringify(d); if (key === stageKey) return; stageKey = key;   // re-render only on change (keeps images and selection)
  const det = $('#detail');
  $('.stage-panel-title', det).textContent = `Stage results: ${stage}`;
  const b = $('.stage-panel-status', det); b.textContent = d.status; b.className = 'stage-panel-status badge ' + d.status;
  $('.stage-panel-info', det).textContent = d.info || '';
  const html = (d.items || []).map(it => {
    const h = it.title ? `<h4>${esc(it.title)}</h4>` : '';
    if (it.kind === 'images') return h + (it.images.length ? `<div class="stage-imgs">${it.images.map(im => `<figure><a href="${esc(im.url)}" target="_blank" rel="noopener"><img src="${esc(im.url)}" alt="${esc(im.caption)}" loading="lazy"></a><figcaption>${esc(im.caption)}</figcaption></figure>`).join('')}</div>` : '<p class="dim">Nothing yet.</p>');
    if (it.kind === 'kv') return h + `<dl class="kv">${it.rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')}</dl>`;
    if (it.kind === 'table') return h + (it.rows.length ? `<div class="scroll"><table><thead><tr>${it.columns.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>${it.rows.map(r => `<tr>${r.map(c => `<td class="${typeof c === 'number' ? 'num' : ''}">${esc(c ?? '–')}</td>`).join('')}</tr>`).join('')}</tbody></table></div>` : '<p class="dim">Nothing yet.</p>');
    if (it.kind === 'text') return h + `<p class="stage-text">${esc(it.text)}</p>`;
    return '';
  }).join('');
  $('.stage-body', det).innerHTML = (d.error ? errorBox(`${stage} failed`, d.error) : '') + (html || '<p class="dim">No results for this stage yet.</p>');
}

// ------------------------------------------------------------ copyable errors
function errorBox(title, detail) {
  return `<div class="errbox"><div class="errbox-head"><span>${esc(title)}</span><button class="copy" type="button">Copy</button></div><pre>${esc(detail)}</pre></div>`;
}
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; }
  catch {   // the async clipboard needs a secure context (localhost is one); fall back to a hidden textarea
    const t = document.createElement('textarea'); t.value = text; t.style.cssText = 'position:fixed;opacity:0';
    document.body.appendChild(t); t.select(); let ok = false; try { ok = document.execCommand('copy'); } catch {} t.remove(); return ok;
  }
}
document.addEventListener('click', async e => {
  const b = e.target.closest('.errbox .copy, button.copy-err'); if (!b) return;
  const text = b.dataset.copy ?? b.closest('.errbox').querySelector('pre').textContent;
  b.dataset.label ??= b.textContent; const ok = await copyText(text);
  b.textContent = ok ? 'Copied' : 'Copy blocked: select the text'; setTimeout(() => { b.textContent = b.dataset.label; }, 1600);
});

// ------------------------------------------------------------ export
async function exportPanel(eid, btn) {
  // 1) the server builds the 2x2 MP4 (15-30 s the first time, cached after); 2) download it through a plain link,
  // which also stays on screen in case the browser (e.g. an editor's built-in one) blocks automatic downloads
  const status = btn.parentElement.querySelector('.export-status');
  btn.dataset.busy = '1'; btn.disabled = true; btn.textContent = 'Exporting…';
  status.className = 'export-status dim'; status.textContent = 'building the 2×2 video, up to ~30 s';
  try {
    const r = await fetch(`/api/episode/${encodeURIComponent(eid)}/export`, { method: 'POST' });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(r.status === 404 || r.status === 405 ? 'this server predates the export: restart run_ui.sh and reload' : (j.detail || r.statusText));
    const a = document.createElement('a'); a.href = j.url; a.download = j.name; document.body.appendChild(a); a.click(); a.remove();
    status.className = 'export-status'; status.innerHTML = `ready (${esc(j.mb)} MB): <a href="${esc(j.url)}" download="${esc(j.name)}">download again</a>`;
  } catch (e) {
    const msg = 'export failed: ' + (e.message || e);
    status.className = 'export-status err'; status.innerHTML = `${esc(msg)} <button class="copy-err" type="button" data-copy="${esc(msg)}">Copy</button>`;
  } finally { btn.textContent = 'Export video'; delete btn.dataset.busy; btn.disabled = false; }
}

// ------------------------------------------------------------ probes
async function loadProbes(eid) {
  let d; try { d = await api(`/api/episode/${encodeURIComponent(eid)}/probes`); } catch { return; }
  if (eid !== current) return;
  const box = $('#detail .probes'); const keys = Object.keys(d).filter(x => !x.startsWith('_'));
  if (!keys.length) { box.innerHTML = '<p class="dim">No probe results yet. Run probes on a tuned asset (MCP tool run_probes).</p>'; return; }
  const bt = lastState && lastState.best && lastState.best.tuned;
  // the server matches probe results to the best trials by material: one result per asset with reference ranges
  let names = d._tuned || [(bt && d[bt]) ? bt : (keys.find(x => /tuned|realistic/.test(x) && !/untuned/.test(x)) || keys[0])];
  if (!Array.isArray(names)) names = [names];
  const stale = !d._tuned && bt;
  const before = {}; for (const n of (d._untuned || [])) { const q = d[n]; if (q) before[q.asset || 'obj'] = Object.fromEntries((q.summary || []).map(r => [r.key, r.value])); }
  const section = name => {
    const p = d[name]; if (!p) return '';
    const prev = before[p.asset || 'obj'] || {}, cloth = !p.type && p.kind && /towel|tshirt/.test(p.kind);
    const rows = (p.summary || []).map(r => {
      const pv = prev[r.key] !== r.value ? prev[r.key] : null, banded = r.lo != null && r.hi != null;
      const vals = [r.lo, r.hi, r.value, pv].filter(v => v != null && typeof v === 'number'), lo = Math.min(...vals), hi = Math.max(...vals), pad = (hi - lo) * 0.2 || 1, a = lo - pad, b = hi + pad;
      const P = v => (100 * (v - a) / (b - a)).toFixed(1) + '%';
      const bar = !vals.length ? '<span class="bar"></span>' : `<span class="bar"><span class="axis"></span>${banded ? `<span class="band" style="left:${P(r.lo)};width:calc(${P(r.hi)} - ${P(r.lo)})"></span>` : ''}${pv == null ? '' : `<span class="dot untuned" style="left:${P(pv)}" title="untuned: ${esc(pv)}"></span>`}${r.value == null ? '' : `<span class="dot ${!banded ? 'tuned' : r.ok ? 'ok' : 'bad'}" style="left:${P(r.value)}"></span>`}</span>`;
      const rng = banded ? ` <span class="dim">(${esc(r.lo)}–${esc(r.hi)}${r.assumed && !cloth ? ', assumed' : ''})</span>` : ' <span class="dim">(no range)</span>';
      return `<div class="row3" title="${esc(r.error || '')}"><span>${esc(r.label)}</span>${bar}<span class="v">${r.value == null ? (r.error ? 'error' : '–') : esc(r.value)}${rng}</span></div>`;
    }).join('');
    const banded = (p.summary || []).filter(r => r.lo != null), nOk = banded.filter(r => r.ok).length;
    const imgs = (p.images || []).map(u => `<figure class="pimg"><img src="${esc(u)}" alt="probe result" loading="lazy"><figcaption>${esc(/hang/.test(u) ? 'Hung by a corner' : /drape/.test(u) ? 'Cusick drape' : 'Probe')}</figcaption></figure>`).join('');
    const head = names.length > 1 || p.type ? `<h4 class="probe-asset">${esc(p.asset || '')} <span class="dim">${esc(p.kind || p.type || '')}</span></h4>` : '';
    return head + rows + (imgs ? `<div class="pimgs">${imgs}</div>` : '') +
      `<p class="probe-note">${esc(name)}: ${nOk} of ${banded.length} inside the reference range (shaded)${Object.keys(prev).length ? '; grey dots show the untuned asset' : ''}. ` +
      (cloth ? `Ranges are typical values for ${esc(p.kind)} fabrics, not exact targets.` : 'Ranges marked assumed are priors for this kind of object, not measurements.') + '</p>';
  };
  box.innerHTML = names.map(section).join('') + (stale ? '<p class="probe-note"><b>Not yet probed for the current tuned material; showing the closest saved run.</b></p>' : '');
}

// ------------------------------------------------------------ refresh
async function refresh() {
  if (!current) return; const eid = current; let s;
  try { s = await api(`/api/episode/${encodeURIComponent(eid)}`); }
  catch (e) {   // deleted (here or in another tab): stop polling it rather than ask about it forever
    if (String(e.message) === '404' && eid === current) {
      current = null; clearInterval(poll); history.replaceState(null, '', location.pathname);
      $('#detail').innerHTML = '<div class="empty"><h1>Episode not in the library</h1><p>It was deleted. Pick another episode on the left.</p></div>'; loadWorkspaces();
    }
    return;
  }
  if (eid !== current) return; const det = $('#detail'); lastState = s;
  $('.ep-title', det).textContent = (s.instructions && s.instructions[0]) || 'DROID episode';
  const lab = eid.split('+')[0], date = (eid.split('+')[2] || '').slice(0, 10);
  $('.ep-info', det).textContent = [lab, date, s.n_frames ? `${s.n_frames} frames` : ''].filter(Boolean).join('  ·  ');
  // what the operator typed while recording; DROID's annotations occasionally belong to another episode
  $('.ep-task', det).textContent = s.recorded_task ? `Recorded task: ${s.recorded_task}` : '';
  const running = s.agent && s.agent.status === 'running';
  $('.agent-model', det).textContent = s.agent && s.agent.model ? `· ${s.agent.model}${running ? '' : ' (last run)'}` : '';
  $('.run', det).disabled = running; $('.stop', det).disabled = !running; $('.run', det).textContent = running ? 'Running…' : 'Run pipeline';
  // default stage for the results panel: the one in progress, else the last one done
  if (!selStage || !STAGES.includes(selStage)) {
    const running = STAGES.find(k => (s.stages[k] || {}).status === 'running');
    selStage = running || [...STAGES].reverse().find(k => (s.stages[k] || {}).status === 'done') || 'fetch';
  }
  $('.stages', det).innerHTML = STAGES.map(k => { const st = (s.stages[k] || {}).status || 'pending'; return `<li class="${esc(st)}${k === selStage ? ' sel' : ''}" data-stage="${esc(k)}" title="${esc(st)}: click for results"><i></i>${esc(k)}</li>`; }).join('');
  $('.stages', det).onclick = ev => { const li = ev.target.closest('li[data-stage]'); if (!li) return; selStage = li.dataset.stage; stageKey = ''; $('.stage-body', det).innerHTML = '<p class="dim">Loading… (mask overlays take a few seconds the first time)</p>'; refresh(); };
  loadStage(eid);
  // failed stages: the full message, selectable and copyable. Only re-rendered when it changes, so a selection survives refreshes.
  const se = $('.stage-errors', det), errs = STAGES.filter(k => (s.stages[k] || {}).status === 'failed')
    .map(k => errorBox(`${k} failed`, [s.stages[k].error, s.stages[k].info].filter(Boolean).join('\n') || 'no message recorded')).join('')
    + (s.agent && s.agent.status === 'failed' ? errorBox(`Agent run failed (${s.agent.model || 'model'})`, s.agent.error || 'no message recorded') : '');
  if (se.dataset.html !== errs) { se.innerHTML = errs; se.dataset.html = errs; }
  const ex = $('.export', det), canExport = !!(s.videos.sim_tuned && s.videos.sim_untuned);
  if (!ex.dataset.busy) { ex.disabled = !canExport; ex.title = canExport ? 'Download these four videos as one 2×2 MP4' : 'Render the sim videos first'; }
  ex.onclick = () => exportPanel(eid, ex);
  for (const v of det.querySelectorAll('video')) {
    const url = s.videos[v.dataset.key], fig = v.parentElement;
    if (url && !v.src.endsWith(url)) { v.src = url; fig.querySelector('.none')?.remove(); }
    if (!url && !fig.querySelector('.none')) fig.insertAdjacentHTML('beforeend', '<span class="none">Not rendered yet</span>');
  }
  const b = s.best || {}, fig = $('.figures', det);
  if (b.tuned_score != null) {
    const gain = b.tuned_score - (b.untuned_score ?? b.tuned_score);
    const tr = (s.results || []).find(r => r.trial === b.tuned) || {}, val = tr.validation;
    fig.innerHTML = `<div class="figure lead"><span class="k">Tuned match (IoU)</span><span class="fig-n">${fmt(b.tuned_score)}</span><span class="sub">occlusion-aware, whole episode</span></div>
      <div class="figure"><span class="k">Untuned match</span><span class="fig-n">${fmt(b.untuned_score)}</span><span class="sub">same scene, naive material</span></div>
      <div class="figure ${gain >= 0 ? 'ok' : 'bad'}"><span class="k">Gain from tuning</span><span class="fig-n">${gain >= 0 ? '+' : ''}${fmt(gain)}</span><span class="sub">tuned minus untuned</span></div>
      <div class="figure ${val ? (val.valid ? 'ok' : 'bad') : ''}"><span class="k">Physical validity</span><span class="fig-n">${val ? (val.valid ? 'Pass' : 'Fail') : '–'}</span><span class="sub">${val ? `${val.bad_frames.length} bad of ${val.frames_checked} frames` : 'not checked yet'}</span></div>`;
  } else fig.innerHTML = `<div class="figure"><span class="k">Status</span><span class="fig-n">${running ? 'Running' : 'Not tuned'}</span><span class="sub">${(s.results || []).length} trials scored so far</span></div>`;
  const tp = b.tuned_phases || {}, up = b.untuned_phases || {};
  $('.phases', det).innerHTML = Object.keys(tp).length ? Object.keys(tp).map(k => {
    const t = tp[k], u = up[k], lo = Math.min(t, u ?? t), hi = Math.max(t, u ?? t), d = u == null ? null : t - u;
    return `<div class="row3"><span>${esc(k)}</span><span class="bar"><span class="axis"></span>
      ${u == null ? '' : `<span class="seg" style="left:${lo * 100}%;width:${(hi - lo) * 100}%"></span><span class="dot untuned" style="left:${u * 100}%"></span>`}
      <span class="dot tuned" style="left:${t * 100}%"></span></span>
      <span class="v">${fmt(t, 2)} ${d == null ? '' : `<span class="${d >= 0 ? 'gain' : 'loss'}">${d >= 0 ? '+' : ''}${fmt(d, 2)}</span>`}</span></div>`;
  }).join('') : '<p class="dim">Appears once a tuned and an untuned run are rendered.</p>';
  const best = b.tuned;
  // sort: ranked (best first, the server's order) or by run # (latest first); click the run # header to switch
  const th = $('.trials th.iter-h', det); th.textContent = trialSort === 'iter' ? 'run # ▾' : 'run #';
  th.onclick = () => { trialSort = trialSort === 'iter' ? 'rank' : 'iter'; refresh(); };
  const rows = trialSort === 'iter' ? [...(s.results || [])].sort((a, b) => (b.iteration || 0) - (a.iteration || 0)) : (s.results || []);
  $('.trials-sort', det).textContent = trialSort === 'iter' ? 'latest first' : 'best first, then the 10 most recent';
  $('.trials tbody', det).innerHTML = rows.length ? rows.map(r => {
    const v = r.validation ? (r.validation.valid ? '<span style="color:var(--ok)">pass</span>' : `<span style="color:var(--bad)">${r.validation.bad_frames.length} bad</span>`) : '';
    const ph = Object.entries(r.phases || {}).map(([k, x]) => `${k} ${x}`).join(', ');
    const err = r.status && r.status !== 'ok' ? [`trial ${r.trial}: ${r.status}`, r.error, r.stderr].filter(Boolean).join('\n') : '';
    const errBtn = err ? `<button class="copy-err" type="button" data-copy="${esc(err)}" title="${esc(err.slice(0, 400))}">Copy error</button>` : '';
    const when = r.started ? new Date(r.started * 1000).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '';
    const it = r.iteration ? `<td class="num iter" title="Trial ${r.iteration} of ${r.n_trials}, started ${esc(when)}">#${r.iteration}<span class="dim">${esc(when)}</span></td>` : '<td></td>';
    return `<tr class="${r.trial === best ? 'best' : ''}">${it}<td class="mono" title="${esc(JSON.stringify(r.values || {}))}">${esc(r.trial)}</td><td class="num">${r.score != null ? fmt(r.score) : esc(r.status)}${errBtn}</td><td>${esc(ph)}</td><td>${v}</td></tr>`;
  }).join('') : '<tr><td colspan="5" class="dim">No trials yet.</td></tr>';
  $('.notes', det).innerHTML = (s.notes || []).slice(-30).reverse().map(n => `<li><span class="dim">${esc(new Date(n.t * 1000).toLocaleString())}</span> ${esc(n.text)}</li>`).join('');
  $('.jobs tbody', det).innerHTML = (s.jobs || []).slice(-25).reverse().map(j => `<tr><td class="mono">${esc(j.name)}</td><td>${esc(j.kind)}</td><td>${esc(j.status)}</td><td class="mono">${esc(j.slurm || j.pid || '')}</td></tr>`).join('');
  let ev = []; try { ev = await api(`/api/episode/${encodeURIComponent(eid)}/transcript?since=${tsince}`); } catch {}
  const feed = $('.feed', det);
  if (!tsince && !ev.length) feed.innerHTML = `<p class="none">${running ? 'Waiting for the agent…' : 'No agent run yet. Press Run pipeline to start one.'}</p>`;
  for (const e of ev) {
    if (!tsince) feed.innerHTML = '';
    tsince = Math.max(tsince, e.n + 1); const p = document.createElement('div'); p.className = 'ev';
    if (e.kind === 'text') p.textContent = e.text;
    else if (e.kind === 'tool') { p.className += ' tool'; p.textContent = e.tool + '(' + JSON.stringify(e.input).slice(1, -1).slice(0, 220) + ')'; }
    else if (e.kind === 'result') {
      p.className += ' res'; p.textContent = e.text;
      if (/"error"|Traceback|Error:/.test(e.text || '')) {   // tool errors: show whole and copyable
        p.className += ' is-err'; p.innerHTML = errorBox('tool error', e.text);
      }
    }
    else if (e.kind === 'done') { p.className += ' done'; p.textContent = 'Finished. ' + e.text; }
    feed.appendChild(p); feed.scrollTop = feed.scrollHeight;
  }
}

loadWorkspaces(); setInterval(loadWorkspaces, 15000);
const first = new URLSearchParams(location.search).get('episode'); if (first) open(first);
}
