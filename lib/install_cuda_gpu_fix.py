"""
install_cuda_gpu_fix.py

Make `tensorflow[and-cuda]` find the GPU in a virtualenv without a manual
LD_LIBRARY_PATH export.

The `nvidia-*-cu12` wheels ship the CUDA runtime under
site-packages/nvidia/*/lib/, but TF only dlopen()s them if they are on the
loader path -- which a bare `python`/Jupyter launch does not set up, so
`tf.config.list_physical_devices("GPU")` comes back empty. This installs a tiny
startup hook into the target venv's site-packages that ctypes-preloads those
.so files at interpreter startup, before any `import tensorflow`.

Idempotent. Run it with the interpreter you want to fix, e.g.:

    .venv-stardist/bin/python lib/install_cuda_gpu_fix.py

Re-run after recreating the venv. Uninstall by deleting the two files it reports.
"""

import site
from pathlib import Path

BOOTSTRAP_NAME = "_jc_cuda_bootstrap.py"
PTH_NAME = "jc_cuda.pth"

BOOTSTRAP_SRC = '''\
"""
Preload the pip-installed NVIDIA CUDA libraries so TensorFlow finds the GPU in
this venv without a manual LD_LIBRARY_PATH. Installed by
lib/install_cuda_gpu_fix.py and triggered at interpreter startup by jc_cuda.pth
(`import _jc_cuda_bootstrap`), so it runs before any `import tensorflow`.
Best-effort and silent: a CPU-only env (no nvidia wheels) is a no-op.
"""


def _preload():
    import os, glob, ctypes
    try:
        import nvidia
    except Exception:
        return
    base = os.path.dirname(nvidia.__file__)
    libs = sorted(glob.glob(os.path.join(base, "*", "lib", "*.so*")))
    pending = list(libs)
    # Several passes so interdependent libs (cudnn -> cublas, ...) resolve
    # regardless of glob order; stop once a pass makes no progress.
    for _ in range(4):
        still = []
        for lib in pending:
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                still.append(lib)
        if len(still) == len(pending):
            break
        pending = still
        if not pending:
            break


_preload()
'''


def main() -> None:
    sp = Path(site.getsitepackages()[0])
    boot = sp / BOOTSTRAP_NAME
    pth = sp / PTH_NAME
    boot.write_text(BOOTSTRAP_SRC)
    pth.write_text(f"import {BOOTSTRAP_NAME[:-3]}\n")
    print(f"Installed:\n  {boot}\n  {pth}")
    print("Verify with:")
    print(
        "  python -c \"import tensorflow as tf; "
        "print(tf.config.list_physical_devices('GPU'))\""
    )


if __name__ == "__main__":
    main()
