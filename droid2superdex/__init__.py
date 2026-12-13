"""droid2superdex: DROID episode -> tuned SuperDex asset."""
import os


def _gl_platform():
    """Offscreen OpenGL for scoring renders: EGL when this process can open the NVIDIA device, else OSMesa (software).
    Opening the device is the real test: a Slurm job without a GPU allocation cannot, even on a GPU node."""
    import glob

    def can_open(dev):
        try:
            os.close(os.open(dev, os.O_RDWR)); return True
        except OSError:
            return False
    # the cgroup exposes only the allocated GPU(s), which need not be /dev/nvidia0
    gpus = [d for d in glob.glob('/dev/nvidia[0-9]*') if d[len('/dev/nvidia'):].isdigit()]
    if not (can_open('/dev/nvidiactl') and any(can_open(d) for d in gpus)):
        return 'osmesa'
    gpu_vars = ('SLURM_JOB_GPUS', 'SLURM_STEP_GPUS', 'CUDA_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL')
    if os.environ.get('SLURM_JOB_ID') and not any(os.environ.get(v) for v in gpu_vars):
        # devices open but no GPU allocated: on some nodes EGL still fails to initialise. Try it once.
        import subprocess, sys
        test = "import os; os.environ['PYOPENGL_PLATFORM'] = 'egl'; import pyrender; r = pyrender.OffscreenRenderer(8, 8); r.delete()"
        try:
            ok = subprocess.run([sys.executable, '-c', test], capture_output=True, timeout=120).returncode == 0
        except Exception:
            ok = False
        return 'egl' if ok else 'osmesa'
    return 'egl'


# Must be set before pyrender / PyOpenGL are imported anywhere in the process. A value chosen here is marked, so a child
# process (a Slurm job inherits the submitting environment, e.g. 'egl' from a GPU host) chooses again for its own node;
# a PYOPENGL_PLATFORM the user set by hand is kept.
_GPU_VARS = ('SLURM_JOB_GPUS', 'SLURM_STEP_GPUS', 'CUDA_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL')
_gpuless_job = bool(os.environ.get('SLURM_JOB_ID')) and not any(os.environ.get(v) for v in _GPU_VARS)
if ('PYOPENGL_PLATFORM' not in os.environ or os.environ.get('D2S_GL_AUTO') == '1'
        or (_gpuless_job and os.environ.get('PYOPENGL_PLATFORM') == 'egl')):   # e.g. submitted by an older process
    os.environ['PYOPENGL_PLATFORM'] = _gl_platform(); os.environ['D2S_GL_AUTO'] = '1'
