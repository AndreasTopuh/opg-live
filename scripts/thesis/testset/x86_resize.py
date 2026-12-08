"""cv2.resize(INTER_LINEAR, uint8) exactly as OpenCV's generic fixed-point code computes it (the x86 wheels on
SageMaker). The ARM build on the laptop hands the call to KleidiCV/Carotene, whose rounding differs."""
import cv2, numpy as np
_orig = cv2.resize


def _axis(n_dst, n_src):
    f = ((np.arange(n_dst) + .5) * (n_src / n_dst) - .5).astype(np.float32); s = np.floor(f).astype(int); f = f - s
    f[s < 0] = 0; s[s < 0] = 0; end = s >= n_src - 1; f[end] = 0; s[end] = n_src - 1
    r = lambda v: np.rint(v * 2048).astype(np.int32)
    return s, np.minimum(s + 1, n_src - 1), r(1 - f), r(f)


def resize(src, dsize=None, dst=None, fx=0, fy=0, interpolation=cv2.INTER_LINEAR):
    if interpolation != cv2.INTER_LINEAR or src.dtype != np.uint8 or not dsize: return _orig(src, dsize, dst, fx, fy, interpolation)
    W, H = dsize; h, w = src.shape[:2]
    if (w, h) == (W, H): return src.copy()
    a = src.reshape(h, w, -1).astype(np.int32); x0, x1, a0, a1 = _axis(W, w); y0, y1, b0, b1 = _axis(H, h)
    t = (a[:, x0] * a0[None, :, None] + a[:, x1] * a1[None, :, None]) >> 4
    out = (((b0[:, None, None] * t[y0]) >> 16) + ((b1[:, None, None] * t[y1]) >> 16) + 2) >> 2
    return np.clip(out, 0, 255).astype(np.uint8).reshape((H, W) + src.shape[2:])


def install(): cv2.resize = resize
