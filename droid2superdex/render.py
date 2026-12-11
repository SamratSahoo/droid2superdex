"""Videos for the UI: real exterior camera, real wrist camera, untuned sim, tuned sim (+ a 4-up comparison)."""
import json, subprocess, numpy as np, cv2, imageio.v2 as iio
from pathlib import Path
from . import config, score
from .workspace import Workspace


def episode_fps(ws: Workspace) -> float:
    t = ws.episode()['t']; return (len(t) - 1) / max(1e-6, t[-1] - t[0])


def real_video(ws: Workspace, cam: str) -> Path:
    """DROID MP4s are stamped 60 fps though recorded at ~15 Hz: re-time to the episode's real rate so it syncs with the sims."""
    out = ws.path('renders', f'real_{cam}.mp4')
    src = ws.path('raw', f'{ws.cams()[cam]}.mp4')
    subprocess.check_call(['ffmpeg', '-loglevel', 'error', '-y', '-r', f'{episode_fps(ws):.4f}', '-i', str(src), '-vf', 'scale=640:-2',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', str(out)])
    return out


def sim_video(ws: Workspace, run, simdir, name: str, size=(640, 360), color=(0.85, 0.85, 0.25)) -> Path:
    out = ws.path('renders', f'sim_{name}.mp4'); frames = list(range(ws.n_frames()))
    imgs = [col for _, col, _, _, _ in score.sim_frames(ws, Path(run), Path(simdir), frames, size=size, color=color)]
    iio.mimwrite(out, imgs, fps=episode_fps(ws), quality=8, macro_block_size=8); return out


def _real_frame(ws: Workspace, cam, i, size):
    """Real frame i (0-based), falling back to the nearest earlier one: ffmpeg can extract one frame fewer than the h5 has."""
    for j in range(i, -1, -1):
        img = cv2.imread(str(ws.path('frames', cam, f'{j + 1:04d}.png')))
        if img is not None: return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), size)
    return np.zeros((size[1], size[0], 3), np.uint8)


def comparison(ws: Workspace, untuned_run, untuned_dir, tuned_run, tuned_dir, labels=('Real · exterior camera', 'Real · wrist camera', 'Sim · untuned asset', 'Sim · tuned asset'), su=None, st=None) -> Path:
    """su / st: already-rendered sim frames (e.g. read back from sim_untuned.mp4 / sim_tuned.mp4); rendered here when None."""
    c = json.loads(ws.path('calib', 'camera.json').read_text()); n = ws.n_frames(); frames = list(range(n))
    W, H = 640, 360
    if su is None: su = [col for _, col, _, _, _ in score.sim_frames(ws, Path(untuned_run), Path(untuned_dir), frames, size=(W, H))]
    if st is None: st = [col for _, col, _, _, _ in score.sim_frames(ws, Path(tuned_run), Path(tuned_dir), frames, size=(W, H))]
    out = ws.path('renders', 'compare_4up.mp4'); wr = iio.get_writer(out, fps=episode_fps(ws), quality=8, macro_block_size=8)
    for i in frames:
        ext, wri = (_real_frame(ws, cam, i, (W, H)) for cam in (c['cam'], 'wrist'))
        # copies: rendered / decoded frames can be read-only or non-contiguous, which cv2 drawing rejects
        tiles = [np.ascontiguousarray(x[..., :3], dtype=np.uint8).copy() for x in (ext, wri, cv2.resize(np.asarray(su[min(i, len(su) - 1)]), (W, H)), cv2.resize(np.asarray(st[min(i, len(st) - 1)]), (W, H)))]
        tiles = [_caption(t, lab, accent=(k == 3)) for k, (t, lab) in enumerate(zip(tiles, labels))]
        G = 8   # dark gutter between tiles, like the UI's 2x2 bench (8 keeps the frame a multiple of 8 for the encoder)
        row = lambda a, b: np.hstack([a, np.full((H, G, 3), BG, np.uint8), b])
        wr.append_data(np.vstack([row(*tiles[:2]), np.full((G, 2 * W + G, 3), BG, np.uint8), row(*tiles[2:])]))
    wr.close(); return out


BG = (15, 17, 21)   # UI background #0f1115
_FONT = None


def _font(px=15):
    global _FONT
    if _FONT is None:
        from PIL import ImageFont
        for f in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf'):
            try: _FONT = ImageFont.truetype(f, px); break
            except OSError: pass
        else: _FONT = ImageFont.load_default()
    return _FONT


def _caption(tile, text, accent=False):
    """UI-style caption: small rounded tag at the top left (dark, or blue for the tuned asset)."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(tile).convert('RGBA'); ov = Image.new('RGBA', im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov); f = _font()
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f); w, h = x1 - x0, y1 - y0
    d.rounded_rectangle((8, 8, 8 + w + 14, 8 + h + 10), 4, fill=(61, 111, 230, 210) if accent else (0, 0, 0, 160))
    d.text((15 - x0, 13 - y0), text, font=f, fill=(255, 255, 255, 255) if accent else (167, 173, 187, 255))
    return np.asarray(Image.alpha_composite(im, ov).convert('RGB'))


EXPORT_STYLE = 2   # bump when the panel layout changes so old exports are rebuilt


def export_panel(ws: Workspace) -> Path:
    """The UI's 2x2 bench as one video (real exterior, real wrist, sim untuned, sim tuned), rebuilt when any input
    video is newer than the export. Reuses the rendered sim videos, so it takes about a minute, not a re-render."""
    a = ws.state().get('artifacts', {}); need = ('sim_untuned', 'sim_tuned')
    missing = [k for k in need if not (a.get(k) and Path(a[k]).exists())]
    if missing: raise FileNotFoundError(f'no {", ".join(missing)} video yet: run the render stage first')
    out = ws.path('renders', 'compare_4up.mp4'); meta = ws.path('renders', 'compare_4up.json')
    srcs = [Path(a[k]) for k in need]
    fresh = out.exists() and meta.exists() and json.loads(meta.read_text()).get('style') == EXPORT_STYLE \
        and all(out.stat().st_mtime >= p.stat().st_mtime for p in srcs)
    if not fresh:
        su = list(iio.mimread(srcs[0], memtest=False)); st = list(iio.mimread(srcs[1], memtest=False))
        best = ws.state().get('best') or {}
        comparison(ws, None, None, None, None, su=su, st=st)
        meta.write_text(json.dumps({'style': EXPORT_STYLE, 'tuned': best.get('tuned'), 'untuned': best.get('untuned')}))
        ws.update(lambda s: s['artifacts'].update(compare=str(out)))
    return out


def all_videos(ws: Workspace, untuned: dict, tuned: dict) -> dict:
    """untuned / tuned: result dicts (run, spec). Writes real_ext.mp4, real_wrist.mp4, sim_untuned.mp4, sim_tuned.mp4, compare_4up.mp4."""
    c = json.loads(ws.path('calib', 'camera.json').read_text()); vids = {}
    vids['real_ext'] = real_video(ws, c['cam']); vids['real_wrist'] = real_video(ws, 'wrist')
    vids['sim_untuned'] = sim_video(ws, untuned['run'], ws.path('sim', f'v_{untuned["spec"]}'), 'untuned')
    vids['sim_tuned'] = sim_video(ws, tuned['run'], ws.path('sim', f'v_{tuned["spec"]}'), 'tuned')
    # reuse the sim videos just written instead of reading each multi-GB recording a second time
    su = list(iio.mimread(vids['sim_untuned'], memtest=False)); st = list(iio.mimread(vids['sim_tuned'], memtest=False))
    vids['compare'] = comparison(ws, untuned['run'], ws.path('sim', f'v_{untuned["spec"]}'), tuned['run'], ws.path('sim', f'v_{tuned["spec"]}'), su=su, st=st)
    ws.update(lambda s: s['artifacts'].update({k: str(v) for k, v in vids.items()}))
    return {k: str(v) for k, v in vids.items()}


def overlay(ws: Workspace, run, simdir, frames, out=None) -> Path:
    """Sim object outline (red) + SAM object (cyan) + SAM robot (magenta) on the real frames of the chosen camera."""
    c = json.loads(ws.path('calib', 'camera.json').read_text()); tiles = []
    for i, col, d_rob, d_all, obj in score.sim_frames(ws, Path(run), Path(simdir), frames, size=(640, 360), with_support=False):
        img = cv2.resize(cv2.imread(str(ws.path('frames', c['cam'], f'{i + 1:04d}.png'))), (640, 360))
        for kind, colr in (('robot', (255, 0, 255)), ('object', (255, 255, 0))):
            m = score.mask(ws, kind, c['cam'], i)
            if m is not None:
                cn, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cn, -1, colr, 2)
        cn, _ = cv2.findContours(obj.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cn, -1, (0, 0, 255), 2)
        cv2.putText(img, f'f{i}', (8, 24), 0, 0.8, (255, 255, 255), 2); tiles.append(img)
    while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
    out = Path(out or ws.path('renders', f'overlay_{Path(run).name}.jpg'))
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)])); return out
