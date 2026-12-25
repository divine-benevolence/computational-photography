"""A small camera, simulated from light to raw numbers, and the steps back to a picture.

The scene was rendered with Blender (tools/render_scene.py), so the true light at every point is known.
Everything works on NumPy arrays of shape (height, width, 3) or (height, width)."""
import pathlib
import numpy as np
from scipy import ndimage as nd

HERE = pathlib.Path(__file__).resolve().parent
WHITE, BLACK, FULL_WELL, READ = 1023, 64, 6000, 2.4       # 10-bit raw, electrons a pixel can hold, read noise in electrons
CAST = np.array([0.52, 1.0, 0.60])                          # how strongly this sensor sees red, green, blue
CCM = np.array([[1.62, -0.48, -0.14], [-0.24, 1.46, -0.22], [0.01, -0.52, 1.51]])   # camera colour to sRGB


def scene(view="main", width=None):
    """Scene-linear light, scaled so that 1.0 is a bright white object in the room."""
    a = np.load(HERE / f"scene_{view}.npz")["rgb"].astype(np.float64) * 2.2
    if width and a.shape[1] != width:
        k = a.shape[1] // width; h, w = a.shape[0] // k * k, a.shape[1] // k * k
        a = a[:h, :w].reshape(h // k, k, w // k, k, 3).mean((1, 3))
    return a


def depth(): return np.load(HERE / "scene_main.npz")["depth"].astype(np.float64)


def bayer(h, w):
    """Which colour each photosite sees: 0 red, 1 green, 2 blue, in the pattern RGGB."""
    c = np.ones((h, w), int); c[0::2, 0::2] = 0; c[1::2, 1::2] = 2; return c


def expose(light, ev=0.0, iso=100, seed=0, noise=True, mosaic=True, tint=(1, 1, 1)):
    """Light -> raw numbers. ev: exposure in stops. iso: 100 uses the full well, 1600 a sixteenth of it. tint: colour of the lamp."""
    rng = np.random.default_rng(seed)
    e = np.clip(light @ np.linalg.inv(CCM).T, 0, None) * CAST * np.array(tint) * 2.0 ** ev * FULL_WELL * 0.8   # electrons
    if mosaic: e = np.take_along_axis(e, bayer(*e.shape[:2])[..., None], 2)[..., 0]
    if noise: e = rng.poisson(np.minimum(e, 1e7)).astype(float) + rng.normal(0, READ, e.shape)
    dn = np.minimum(e, FULL_WELL) * (iso / 100) / FULL_WELL * (WHITE - BLACK) + BLACK
    return np.clip(np.round(dn), 0, WHITE).astype(np.uint16)


def normalize(raw): return (raw.astype(float) - BLACK) / (WHITE - BLACK)


def demosaic(m):
    """Gradient-corrected linear interpolation (Malvar, He and Cutler, 2004). It assumes that the three colours change together,
    so the mosaic is balanced first and unbalanced again at the end."""
    c = bayer(*m.shape); m = m / CAST[c]; g = np.array([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]]) / 8
    r1 = np.array([[0, 0, .5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, .5, 0, 0]]) / 8
    x = np.array([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]]) / 8
    f = lambda k: nd.convolve(m, k, mode="mirror"); G, H, V, X = f(g), f(r1), f(r1.T), f(x)
    out = np.zeros(m.shape + (3,)); rows = np.arange(m.shape[0])[:, None] % 2 == 0; gr, gb = (c == 1) & rows, (c == 1) & ~rows
    out[..., 1] = np.where(c == 1, m, G)
    out[..., 0] = np.select([c == 0, gr, gb], [m, H, V], X); out[..., 2] = np.select([c == 2, gb, gr], [m, H, V], X)
    return out * CAST


def white_balance(rgb, gains=None): return rgb * (1 / CAST if gains is None else gains)
def color_correct(rgb): return rgb @ CCM.T
def srgb(x): x = np.clip(x, 0, 1); return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)
def tone(x, a=2.0, white=1.0):
    """Reinhard's curve: brighten by a, let the highlights roll off, and send `white` to 1."""
    x = np.clip(x, 0, None) * a; return x * (1 + x / (a * white) ** 2) / (1 + x)


def develop(raw, gain=1.0, tonemap=False, clip=True):
    """The whole way: raw -> picture with values 0 to 1, ready for a screen."""
    x = demosaic(normalize(raw)); x = np.minimum(x, 1.0) if clip else x
    x = color_correct(np.minimum(white_balance(x), 1.0 / CAST.max()) if clip else white_balance(x)) * gain
    return srgb(tone(x) if tonemap else x)


def psnr(a, b, peak=1.0): return float(10 * np.log10(peak ** 2 / max(np.mean((np.asarray(a, float) - b) ** 2), 1e-10)))      # identical pictures: 100
