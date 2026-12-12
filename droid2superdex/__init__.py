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
    return 'egl' if can_open('/dev/nvidiactl') and any(can_open(d) for d in gpus) else 'osmesa'


# Must be set before pyrender / PyOpenGL are imported anywhere in the process.
os.environ.setdefault('PYOPENGL_PLATFORM', _gl_platform())
