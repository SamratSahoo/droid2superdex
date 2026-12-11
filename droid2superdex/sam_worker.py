"""SAM 3 segmentation worker (runs in the SAM env: torch + transformers >= 5 with Sam3).

Writes binary PNG masks into <episode>/masks/: <kind>_<cam>_<NNNN>.png (NNNN = 1-based frame number).
  object : the manipulated object (text prompt, video tracking filtered by per-frame detections)
  robot  : the robot arm + gripper (text prompt 'robot', video tracking)
  table  : support surface (per-frame image detection) on a few frames

usage: python -m droid2superdex.sam_worker EPISODE_DIR --object "black t-shirt" [--cams ext2,wrist] [--table "white round table"]
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch, cv2
from PIL import Image

MODEL = 'facebook/sam3'


def frames(d: Path):
    return sorted(d.glob('*.png'))


def video_pcs(paths, prompt, dev='cuda'):
    from transformers import Sam3VideoModel, Sam3VideoProcessor
    model = Sam3VideoModel.from_pretrained(MODEL).to(dev, dtype=torch.bfloat16).eval(); proc = Sam3VideoProcessor.from_pretrained(MODEL)
    imgs = [np.asarray(Image.open(p).convert('RGB')) for p in paths]; H, W = imgs[0].shape[:2]
    sess = proc.init_video_session(video=imgs, inference_device=dev, processing_device='cpu', video_storage_device='cpu', dtype=torch.bfloat16)
    sess = proc.add_text_prompt(inference_session=sess, text=prompt)
    out = np.zeros((len(imgs), H, W), bool)
    with torch.no_grad():
        for o in model.propagate_in_video_iterator(inference_session=sess):
            r = proc.postprocess_outputs(sess, o); m = r['masks']
            if len(m): out[o.frame_idx] = m.bool().any(0).cpu().numpy()
    del model; torch.cuda.empty_cache(); return out


def image_pcs(paths, prompt, thr=0.4, dev='cuda'):
    from transformers import Sam3Model, Sam3Processor
    model = Sam3Model.from_pretrained(MODEL).to(dev).eval(); proc = Sam3Processor.from_pretrained(MODEL)
    out = []
    for p in paths:
        im = Image.open(p).convert('RGB'); inp = proc(images=im, text=prompt, return_tensors='pt').to(dev)
        with torch.no_grad(): o = model(**inp)
        r = proc.post_process_instance_segmentation(o, threshold=thr, mask_threshold=0.5, target_sizes=inp['original_sizes'].tolist())[0]
        out.append(r['masks'].bool().any(0).cpu().numpy() if len(r['masks']) else np.zeros((im.height, im.width), bool))
    del model; torch.cuda.empty_cache(); return np.array(out)


def keep_overlapping(mask, ref, min_frac=0.3):
    n, lab = cv2.connectedComponents(mask.astype(np.uint8)); keep = np.zeros_like(mask)
    for k in range(1, n):
        c = lab == k
        if (c & ref).sum() >= min_frac * c.sum(): keep |= c
    return keep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('episode_dir'); ap.add_argument('--object', required=True)
    ap.add_argument('--cams', default='ext1,ext2,wrist'); ap.add_argument('--table', default='table')
    ap.add_argument('--table_stride', type=int, default=3)
    a = ap.parse_args(); E = Path(a.episode_dir); M = E / 'masks'; M.mkdir(exist_ok=True); stats = {}
    for cam in a.cams.split(','):
        paths = frames(E / 'frames' / cam); t0 = time.time()
        vo = video_pcs(paths, a.object); io = image_pcs(paths, a.object)
        ker = np.ones((15, 15), np.uint8); obj = []
        for f in range(len(paths)):
            k = keep_overlapping(vo[f], cv2.dilate(io[f].astype(np.uint8), ker).astype(bool))
            obj.append(k if k.sum() else io[f])
        rob = video_pcs(paths, 'robot')
        tab_idx = list(range(0, len(paths), a.table_stride)); tab = image_pcs([paths[i] for i in tab_idx], a.table)
        for f in range(len(paths)):
            cv2.imwrite(str(M / f'object_{cam}_{f + 1:04d}.png'), obj[f].astype(np.uint8) * 255)
            cv2.imwrite(str(M / f'robot_{cam}_{f + 1:04d}.png'), rob[f].astype(np.uint8) * 255)
        for j, i in enumerate(tab_idx):
            cv2.imwrite(str(M / f'table_{cam}_{i + 1:04d}.png'), tab[j].astype(np.uint8) * 255)
        stats[cam] = {'frames': len(paths), 'object_px_mean': float(np.mean([o.sum() for o in obj])),
                      'robot_px_mean': float(rob.reshape(len(rob), -1).sum(1).mean()), 'sec': round(time.time() - t0)}
        print(cam, stats[cam], flush=True)
    (M / 'stats.json').write_text(json.dumps({'object_prompt': a.object, 'table_prompt': a.table, 'cams': stats}, indent=1))


if __name__ == '__main__':
    main()
