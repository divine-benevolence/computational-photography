#!/usr/bin/env python3
"""Every picture and every number in the captions of this guide.

    python3 tools/make_images.py            all chapters, in parallel
    python3 tools/make_images.py 03 07      only some
Writes assets/img/*.webp and assets/js/data.js."""
import json, pathlib, subprocess, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "code")); IMG = ROOT / "assets/img"; TMP = ROOT / "tools/.data"
import numpy as np, cam
from scipy import ndimage as nd
from PIL import Image
def save(name, a, q=84, size=None):
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype("uint8")); im = im.resize(size, Image.NEAREST) if size else im; im.save(IMG / f"{name}.webp", quality=q, method=6)
def show(x, g=1.): return cam.srgb(x * g)
def crop(a, y, x, h, w): return a[y:y + h, x:x + w]
def big(a, k): return a.repeat(k, 0).repeat(k, 1)
def resize(a, w): h = round(a.shape[0] * w / a.shape[1]); return np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype("uint8")).resize((w, h), Image.LANCZOS)) / 255.
def shift(a, dy, dx, order=3): return np.stack([nd.shift(a[..., c], (dy, dx), order=order, mode="nearest") for c in range(3)], 2) if a.ndim == 3 else nd.shift(a, (dy, dx), order=order, mode="nearest")

def c01():
    L = cam.scene(); g = (L @ [.2126, .7152, .0722]); out = []
    for n in (1, 10, 100, 1000):
        r = np.random.default_rng(0); e = r.poisson(np.clip(g, 0, 1.6) * n); save(f"photons-{n}", np.repeat(cam.srgb(e / n)[..., None], 3, 2)[:, 120:840], 80); out.append([n, round(float(np.sqrt(n)), 1)])
    return {"photons": out}
def c02():
    L = cam.scene(); res = []
    for iso, ev in ((100, 0), (400, -2), (1600, -4), (6400, -6)):
        p = cam.develop(cam.expose(L, ev, iso)); save(f"iso-{iso}", crop(p, 250, 330, 260, 390)); res.append([iso, round(cam.psnr(p, show(np.clip(L, 0, 1))), 1)])
    # photon transfer: noise against signal
    s = np.geomspace(1, cam.FULL_WELL, 25); ptc = [[round(float(v), 1), round(float(np.hypot(np.sqrt(v), cam.READ)), 2)] for v in s]
    dark = L * 2. ** -5; a = cam.expose(dark, 0, 100); b = cam.expose(dark, 0, 100, noise=False); save("shadow-clean", crop(cam.develop(b, 32), 250, 330, 260, 390)); save("shadow", crop(cam.develop(a, 32), 250, 330, 260, 390))
    return {"iso": res, "ptc": ptc}
def c03():
    L = cam.scene(); raw = cam.expose(L, 0, noise=False); m = cam.normalize(raw); c = cam.bayer(*m.shape); y, x, h, w = 430, 765, 80, 120; k = 4
    col = np.zeros(m.shape + (3,)); np.put_along_axis(col, c[..., None], m[..., None], 2); fin = lambda q: show(cam.color_correct(cam.white_balance(q)))
    near = np.zeros_like(col); q = m.reshape(m.shape[0] // 2, 2, -1, 2); near[..., 0] = big(q[:, 0, :, 0], 2); near[..., 1] = big(q[:, 0, :, 1], 2); near[..., 2] = big(q[:, 1, :, 1], 2)
    lin = np.stack([nd.convolve(np.where(c == i, m, 0), np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4 if i != 1 else np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4, mode="mirror") for i in range(3)], 2)
    T = show(np.clip(L, 0, 1)); R = {}
    for n, p in (("mosaic", col ** .5 * 1.2), ("nearest", fin(near)), ("linear", fin(lin)), ("malvar", fin(cam.demosaic(m))), ("truth", T)):
        save("dm-" + n, big(crop(p, y, x, h, w), k), 88)
        ok = np.s_[262:600, 600:950]                              # a part without clipped highlights
        if n not in ("mosaic", "truth"): R[n] = round(cam.psnr(np.clip(p, 0, 1)[ok], T[ok]), 1)
    save("dm-where", resize(T, 480)); return {"dm": R}
def c04():
    L = cam.scene(); raw = cam.expose(L, 0, 100); m = cam.normalize(raw); d = cam.demosaic(m); wb = np.minimum(cam.white_balance(d), 1 / CASTMAX); cc = cam.color_correct(wb); W = 960
    c = cam.bayer(*m.shape); col = np.zeros(m.shape + (3,)); np.put_along_axis(col, c[..., None], np.clip(m, 0, 1)[..., None], 2)
    st = {"raw": np.repeat(np.clip(m, 0, 1)[..., None], 3, 2), "mosaic": col, "demosaic": d, "wb": wb, "ccm": cc, "gamma": cam.srgb(cc), "tone": cam.srgb(cam.tone(cc)), "final": None}
    y = cam.srgb(cam.tone(cc)); l = y @ [.299, .587, .114]; s = l - nd.gaussian_filter(l, 1.2); y = np.clip(y + .55 * s[..., None], 0, 1); g = y.mean(2, keepdims=True); st["final"] = np.clip(g + (y - g) * 1.12, 0, 1)
    for k, v in st.items(): save("step-" + k, v, 82)
    return {}
CASTMAX = float(cam.CAST.max())
def lab(rgb):
    M = np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]); X = np.clip(rgb, 0, None) @ M.T / [.9505, 1, 1.089]; f = np.where(X > .008856, np.cbrt(X), 7.787 * X + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
PATCH = None
def patches(a):
    """mean colour of the 24 fields of the chart, found by projecting their corners (positions measured once in the rendered picture)"""
    H, W = a.shape[:2]; tl, tr, bl, br = [np.array(p) * W / 960 for p in ((601, 261), (835, 260), (603, 414), (840, 415))]; out = []
    for r in range(4):
        for c in range(6):
            u, v = (c + .5) / 6, (r + .5) / 4; p = (tl * (1 - u) + tr * u) * (1 - v) + (bl * (1 - u) + br * u) * v; x, y = p.astype(int); out.append(a[y - 5:y + 6, x - 5:x + 6].mean((0, 1)))
    return np.array(out)
def c05():
    L = cam.scene(); R = {}
    warm = np.array([1.45, 1., .48]); cool = np.array([.80, 1., 1.30])
    for n, k in (("warm", warm), ("cool", cool)):
        raw = cam.expose(L, -.4, 100, noise=False, tint=k); d = np.minimum(cam.demosaic(cam.normalize(raw)), 1); f = lambda g: show(cam.color_correct(np.minimum(d * g, g.min())), 1.3)
        ok = (d.max(2) < .9); grey = d[ok].mean(0); grey = grey[1] / grey; pt = np.percentile(d[ok], 99.5, axis=0); pt = pt[1] / pt; true = 1 / (cam.CAST * k); true = true / true[1]
        for m, g in (("none", 1 / cam.CAST), ("grey", grey), ("white", pt), ("true", true)): g = g / g[1] ; save(f"wb-{n}-{m}", resize(f(g), 480)); R[f"{n}-{m}"] = round(float(np.degrees(np.arccos(np.clip(np.dot(g, true) / np.linalg.norm(g) / np.linalg.norm(true), -1, 1)))), 1)
    raw = cam.expose(L, 0, noise=False); wb = np.minimum(cam.white_balance(cam.demosaic(cam.normalize(raw))), 2); T = patches(L); A, B = patches(wb), patches(cam.color_correct(wb)); s = lambda q: q * T[19].mean() / q[19].mean()
    dE = lambda q: np.linalg.norm(lab(s(q) / T[18].max()) - lab(T / T[18].max()), axis=1); R["dE"] = [round(float(dE(A).mean()), 1), round(float(dE(B).mean()), 1)]; R["chart"] = [[[round(float(v), 3) for v in show(s(q)[i] / T[18].max())] for q in (T, A, B)] for i in range(24)]
    return {"wb": R}
def fuse(imgs, levels=7):
    """exposure fusion (Mertens, Kautz and Van Reeth, 2007)"""
    down = lambda a: nd.gaussian_filter(a, (1, 1) + (0,) * (a.ndim - 2))[::2, ::2]
    def up(a, sh): b = np.zeros(sh); b[::2, ::2] = a[: (sh[0] + 1) // 2, : (sh[1] + 1) // 2]; return nd.gaussian_filter(b, (1, 1) + (0,) * (b.ndim - 2)) * 4
    w = [np.exp(-((i - .5) ** 2) / .08).prod(2) * (i.std(2) + .05) + 1e-9 for i in imgs]; t = sum(w); w = [q / t for q in w]; out = None
    for i, q in zip(imgs, w):
        gw, gi = [q], [i]
        for _ in range(levels): gw.append(down(gw[-1])); gi.append(down(gi[-1]))
        lp = [gi[l] - up(gi[l + 1], gi[l].shape) for l in range(levels)] + [gi[-1]]; lp = [a * b[..., None] for a, b in zip(lp, gw)]; out = lp if out is None else [a + b for a, b in zip(out, lp)]
    r = out[-1]
    for l in range(levels - 1, -1, -1): r = up(r, out[l].shape) + out[l]
    return np.clip(r, 0, 1)
def local_tone(L, target=.55):
    """base and detail in the logarithm of the light, base by a guided filter"""
    l = np.log2(L @ [.2126, .7152, .0722] + 1e-4); box = lambda a, r=24: nd.uniform_filter(a, 2 * r + 1); m, v = box(l), box(l * l) - box(l) ** 2; a = v / (v + .35); b = m - a * m; base = box(a) * l + box(b); det = l - base
    lo, hi = np.percentile(base, [2, 99.6]); nb = (base - hi) * target; k = 2 ** (nb + det * 1.1 - l); return L * k[..., None]
def c06():
    L = cam.scene(); save("tone-clip", show(L)); save("tone-dark", show(L, 1 / 24)); save("tone-global", cam.srgb(cam.tone(L, 3.2, 14))); save("tone-local", cam.srgb(local_tone(L) * .95))
    h, e = np.histogram(np.log2(np.clip(L @ [.2126, .7152, .0722], 2 ** -9, 64)), 45, (-9, 6)); return {"hist": [[round(float(x), 2), int(v)] for x, v in zip(e, h)]}
def register(ref, img):
    """translation by phase correlation, refined to a tenth of a pixel"""
    w = np.outer(np.hanning(ref.shape[0]), np.hanning(ref.shape[1])); F = np.fft.fft2((ref - ref.mean()) * w) * np.conj(np.fft.fft2((img - img.mean()) * w)); c = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real; p = np.array(np.unravel_index(c.argmax(), c.shape)); s = []
    for k in (0, 1):
        q = [c[tuple((p + (d if k == 0 else 0, d if k == 1 else 0)) % c.shape)] for d in (-1, 0, 1)]; den = q[0] - 2 * q[1] + q[2]; s.append(p[k] + (0 if den == 0 else .5 * (q[0] - q[2]) / den))
    return [v - n if v > n / 2 else v for v, n in zip(s, c.shape)]
def burst(L, n, ev, iso, seed=3, amp=5., mover=True):
    r = np.random.default_rng(seed); path = np.cumsum(r.normal(0, amp / 2, (n, 2)), 0); path -= path[0]; fr = []
    for i in range(n):
        a = L.copy()
        if mover: a = place(a, i)
        fr.append(cam.expose(np.clip(shift(a, *path[i], order=1), 0, None), ev, iso, seed=100 + i))
    return fr, path
def place(a, i):
    """something that moves: a yellow ball rolls over the table"""
    H, W = a.shape[:2]; yy, xx = np.mgrid[:H, :W]; cy, cx, R = 505, 560 + i * 22, 24; d2 = ((yy - cy) ** 2 + (xx - cx) ** 2) / R ** 2; s = np.clip(1 - d2, 0, 1); sh = (.12 + .9 * np.sqrt(s) * (1 - (xx - cx) / R * .35 - (yy - cy) / R * .45) / 1.6)[..., None]; m = np.clip((1 - d2) * 6, 0, 1)[..., None]; return a * (1 - m) + m * sh * np.array([.9, .62, .05])
def merge(raws, robust=True, ev=0., gain=1.):
    """align to the first frame, then average; robust: a value counts less the further it is from the reference"""
    R = [cam.demosaic(cam.normalize(q)) for q in raws]; g = [nd.gaussian_filter(q[..., 1], 1.5) for q in R]; ref = R[0]; acc = ref.copy(); wsum = np.ones(ref.shape[:2] + (1,)); sh = []
    sm = nd.gaussian_filter(ref, (3, 3, 0)); sig = None
    for q, gg in zip(R[1:], g[1:]):
        d = register(g[0], gg); sh.append(d); a = shift(q, *d, order=1)
        if robust:
            diff = np.abs(nd.gaussian_filter(a, (3, 3, 0)) - sm).max(2); sig = max(np.median(diff) * 3, 1e-4) if sig is None else sig; w = np.clip(1.5 - diff / sig / 1.6, 0, 1)[..., None]
        else: w = np.ones(ref.shape[:2] + (1,))
        acc += a * w; wsum += w
    return acc / wsum, sh, wsum
def finish(x, gain=1., tm=False): x = cam.color_correct(np.minimum(cam.white_balance(x), 1 / CASTMAX)) * gain; return cam.srgb(cam.tone(x) if tm else x)
def c07():
    L = cam.scene(); ev = -5; fr, path = burst(L, 8, ev, 3200); T = show(np.clip(place(L, 0), 0, 1)); g = 1.; B = (330, 380, 260, 390); R = {}
    single = finish(cam.demosaic(cam.normalize(fr[0]))); naive = finish(sum(cam.demosaic(cam.normalize(q)) for q in fr) / 8); al, sh, _ = merge(fr, False); rb, _, w = merge(fr, True)
    for n, p in (("single", single), ("naive", naive), ("aligned", finish(al)), ("robust", finish(rb))): save("burst-" + n, crop(p, *B)); R[n] = round(cam.psnr(np.clip(p, 0, 1)[250:600, 40:900], T[250:600, 40:900]), 1)
    save("burst-weights", crop(np.repeat(w / 8, 3, 2), *B)); R["shift"] = [[round(float(-a), 2), round(float(-b), 2), round(float(p[0]), 2), round(float(p[1]), 2)] for (a, b), p in zip(sh, path[1:])]; return {"burst": R}
def c08():
    L = cam.scene(); evs = (1, -2, -5); fr = [cam.expose(L, e, 100, seed=i) for i, e in enumerate(evs)]
    for e, q in zip(evs, fr): save(f"hdr-ev{e}", resize(cam.develop(q), 480))
    num = den = 0
    for e, q in zip(evs, fr): m = cam.normalize(q); w = np.where(m > .95, 1e-6 if e == min(evs) else 0, np.minimum(1, m * 6 + .02)) * 2. ** e; num = num + w * m / 2. ** e; den = den + w
    rad = cam.demosaic(num / np.maximum(den, 1e-12)); top = 2. ** -min(evs) / CASTMAX; rad = cam.color_correct(np.minimum(cam.white_balance(rad), top)) * 1.25; save("hdr-merged", cam.srgb(local_tone(np.clip(rad, 1e-4, None)) * .95)); save("hdr-fusion", fuse([np.clip(cam.develop(q), 0, 1) for q in fr])); save("hdr-single", cam.develop(fr[1], 4.))
    ok = L.max(2) < 30; return {"hdr": {"err": round(float(np.median(np.abs(np.log2((np.clip(rad[ok].mean(1), 0, None) + 1e-4) / (L[ok].mean(1) + 1e-4))))), 3)}}
def c09():
    L = cam.scene(); ev = -7.; B = (250, 330, 260, 390); R = {}; T = show(np.clip(L, 0, 1)); g = 1.
    one = cam.develop(cam.expose(L, ev, 6400), 2.); n = 16; r = np.random.default_rng(5); path = np.cumsum(r.normal(0, 1.1, (n * 8, 2)), 0)
    lng = sum(shift(L, *path[i], order=1) for i in range(0, n * 8, 4)) / (n * 2); lng = cam.develop(cam.expose(np.clip(lng, 0, None), ev + 4, 800))
    fr = [cam.expose(np.clip(shift(L, *(path[i * 8] - path[0]), order=1), 0, None), ev, 6400, seed=i) for i in range(n)]; m, _, _ = merge(fr, True); mg = finish(m, 2.); l = m.copy()
    mb = np.minimum(m / cam.CAST, 1); ycc = finish(np.stack([nd.gaussian_filter(mb[..., c] - mb[..., 1], 3) + nd.gaussian_filter(mb[..., 1], .7) for c in range(3)], 2) * cam.CAST, 2.)
    for k, p in (("single", one), ("long", lng), ("merged", mg), ("clean", ycc)): save("night-" + k, crop(np.clip(p, 0, 1), *B)); R[k] = round(cam.psnr(np.clip(p, 0, 1)[250:600, 40:900], T[250:600, 40:900]), 1)
    return {"night": R}
def c10():
    L = np.clip(cam.scene(), 0, 1.2); r = np.random.default_rng(2); n = 16; k = 3; H, W = L.shape[0] // k * k, L.shape[1] // k * k; L = L[:H, :W]; sub = r.uniform(0, k, (n, 2)); sub[0] = 0; low = []
    lowres = lambda a: a.reshape(H // k, k, W // k, k, 3).mean((1, 3))
    for i, (dy, dx) in enumerate(sub): a = lowres(shift(L, dy, dx, order=1)); low.append(np.clip(a + r.normal(0, .006, a.shape), 0, None))
    up = lambda a: np.clip(np.stack([nd.zoom(a[..., c], k, order=3, mode="nearest", grid_mode=True) for c in range(3)], 2), 0, 1.2); num = np.zeros_like(L); den = np.zeros((H, W, 1)); yy, xx = np.mgrid[:H // k, :W // k]
    for a, (dy, dx) in zip(low, sub):                              # put each sample where it was taken
        py, px = np.round(yy * k + 1 - dy).astype(int), np.round(xx * k + 1 - dx).astype(int); ok = (py >= 0) & (px >= 0) & (py < H) & (px < W); np.add.at(num, (py[ok], px[ok]), a[ok]); np.add.at(den, (py[ok], px[ok]), 1.)
    G = lambda a: nd.gaussian_filter(a, (.62, .62, 0)); sr = G(num) / np.maximum(G(den), 1e-3)
    for _ in range(12):                                            # iterative back-projection
        e = np.zeros_like(sr)
        for a, (dy, dx) in zip(low, sub): e += shift(big(a - lowres(shift(sr, dy, dx, order=1)), k), -dy, -dx, order=1)
        sr = np.clip(sr + .9 * e / n, 0, None)
    B = (420, 740, 130, 195); R = {}; T = show(L)
    for name, p in (("low", show(big(low[0], k))), ("bicubic", show(up(low[0]))), ("multi", show(sr)), ("truth", T)): save("sr-" + name, big(crop(p, *B), 2)); R[name] = round(cam.psnr(np.clip(p, 0, 1)[260:600, 40:900], T[260:600, 40:900]), 1)
    return {"sr": R}
def c11():
    L, R0 = cam.scene(), cam.scene("right"); z = cam.depth(); gl, gr = [cam.srgb(a @ [.2126, .7152, .0722]) for a in (L, R0)]; f = 30 / 36 * 960; base = .065; D = 72; cost = []
    for d in range(8, D):
        s = np.zeros_like(gr); s[:, d:] = gr[:, :-d]; cost.append(nd.uniform_filter(np.minimum(np.abs(gl - s), .12), 9))
    cost = np.array(cost); disp = cost.argmin(0) + 8.; second = np.sort(cost, 0)[4]; sure = (second - cost.min(0)) > .0035; med = nd.median_filter(disp, 9); zz = f * base / med; vis = lambda q: np.clip(1.15 - (1 / .9 - 1 / np.clip(q, .5, 9)) * -1 - 1.11 * 0, 0, 1)
    dv = lambda q: np.repeat(np.clip((1 / np.clip(q, .8, 9) - .25) / 1.0, 0, 1)[..., None], 3, 2); save("depth-true", resize(dv(z), 480)); a = dv(zz); a[~sure] = a[~sure] * .35 + np.array([.55, .12, .10]) * .65; save("depth-stereo", resize(a, 480)); good = np.abs(zz - z) / z < .08
    def blur(depth, focus, N=1.4, F=.085):                            # layers from far to near
        c = np.abs(1 / focus - 1 / np.clip(depth, .3, 9)) * F * F / N * 960 / .036 / 2; c = np.clip(c * 1.0, 0, 26); inv = 1 / np.clip(depth, .3, 9); out = np.zeros_like(L); acc = np.zeros(L.shape[:2] + (1,)); ed = np.quantile(inv, np.linspace(0, 1, 25)); X = np.clip(L, 0, 12)
        for lo, hi in zip(ed[:-1], ed[1:]):
            m = ((inv >= lo) & (inv <= hi)).astype(float); 
            if m.sum() == 0: continue
            r = float(np.median(c[m > 0])); n = int(np.ceil(r)); yy, xx = np.mgrid[-n:n + 1, -n:n + 1]; k = np.clip(r + .5 - np.hypot(yy, xx), 0, 1); k /= k.sum(); import scipy.signal as sg
            mm = np.clip(sg.fftconvolve(m, k, mode="same"), 0, 1)[..., None]; cc = np.stack([sg.fftconvolve(X[..., i] * m, k, mode="same") for i in range(3)], 2); out = out * (1 - mm) + np.clip(cc, 0, None); acc = acc * (1 - mm) + mm
        return out / np.maximum(acc, 1e-3)
    save("portrait-sharp", show(L)); save("portrait-true", show(blur(z, 1.95))); save("portrait-near", show(blur(z, 1.42))); save("portrait-stereo", show(blur(zz, 1.95))); save("portrait-gauss", show(np.where((np.abs(1 / z - 1 / 1.95) < .06)[..., None], L, nd.gaussian_filter(np.clip(L, 0, 1), (9, 9, 0)))))
    return {"stereo": {"right": round(float(good[:, 80:].mean()), 3), "sure": round(float(good[:, 80:][sure[:, 80:]].mean()), 3), "share": round(float(sure[:, 80:].mean()), 3)}}
def c12():
    import cv2
    P = [np.clip(show(cam.scene(v), 1.15 * g) if False else cam.srgb(cam.tone(cam.scene(v) * g, 2.6, 8)), 0, 1) for v, g in (("pan0", 1.), ("pan1", .82), ("pan2", 1.12))]; U = [(p * 255).astype("uint8")[..., ::-1].copy() for p in P]
    for i, p in enumerate(P): save(f"pano-{i}", p)
    s = cv2.SIFT_create(4000); K = [s.detectAndCompute(u, None) for u in U]
    def H(i, j):
        m = cv2.BFMatcher().knnMatch(K[i][1], K[j][1], k=2); g = [a for a, b in m if a.distance < .75 * b.distance]; A = np.float32([K[i][0][q.queryIdx].pt for q in g]); B = np.float32([K[j][0][q.trainIdx].pt for q in g]); h, ok = cv2.findHomography(A, B, cv2.RANSAC, 2.5); return h, g, ok.ravel().astype(bool), A, B
    h0, g0, ok0, A0, B0 = H(0, 1); h2, g2, ok2, *_ = H(2, 1); h, w = P[0].shape[:2]; pad = np.array([[1, 0, 300], [0, 1, 70], [0, 0, 1.]]); size = (w + 620, h + 150)
    vis = np.hstack([P[0], np.ones((h, 16, 3)), P[1]]); im = (vis * 255).astype("uint8").copy(); rng = np.random.default_rng(1)
    for good, col, num in ((~ok0, (184, 50, 46), 14), (ok0, (17, 150, 130), 60)):
        for q in rng.permutation(np.where(good)[0])[:num]: cv2.line(im, tuple(int(v) for v in A0[q]), (int(B0[q][0]) + w + 16, int(B0[q][1])), col, 1, cv2.LINE_AA)
    save("pano-match", im / 255.)
    lin = lambda p: np.where(p <= .04045, p / 12.92, ((p + .055) / 1.055) ** 2.4); acc = 0; ws = 0; hard = np.zeros((size[1], size[0], 3)); ref = None; W0 = np.minimum(np.minimum(*np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))), 1 - np.maximum(*np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h)))) * 2
    wr = [cv2.warpPerspective(lin(p).astype("float32"), pad @ q, size, flags=cv2.INTER_CUBIC) for p, q in zip(P, (h0, np.eye(3), h2))]; mk = [cv2.warpPerspective(W0.astype("float32"), pad @ q, size) for q in (h0, np.eye(3), h2)]; gains = []
    for i in range(3): o = (mk[i] > .05) & (mk[1] > .05); gains.append(float(np.median(wr[1][o].mean(1) / np.maximum(wr[i][o].mean(1), 1e-3))))
    for i in (0, 2, 1): m = mk[i] > 0; hard[m] = wr[i][m]
    for a, b, g in zip(wr, mk, gains): b2 = b[..., None] ** 2; acc = acc + np.clip(a, 0, None) * g * b2; ws = ws + b2
    bl = np.where(ws > 1e-6, acc / np.maximum(ws, 1e-6), 1.); hard[(mk[0] + mk[1] + mk[2]) == 0] = 1.; save("pano-hard", cam.srgb(hard)); save("pano", cam.srgb(bl)); return {"pano": {"matches": int(len(ok0)), "good": int(ok0.sum()), "gains": [round(g, 2) for g in gains]}}
def c13():
    from skimage.restoration import denoise_nl_means, denoise_bilateral, denoise_wavelet
    L = cam.scene(); r = np.random.default_rng(0); T = show(np.clip(L, 0, 1)); N = np.clip(T + r.normal(0, .10, T.shape), 0, 1); B = (300, 330, 260, 390); R = {}; sl = np.s_[200:640]
    X = {"noisy": N, "gauss": nd.gaussian_filter(N, (1.5, 1.5, 0)), "bilateral": denoise_bilateral(N[sl], sigma_color=.22, sigma_spatial=3, channel_axis=2), "wavelet": denoise_wavelet(N, channel_axis=2, convert2ycbcr=True, sigma=.10, rescale_sigma=True), "nlm": denoise_nl_means(N, h=.075, sigma=.10, patch_size=5, patch_distance=9, channel_axis=2, fast_mode=True), "truth": T}
    for k, p in X.items(): q = p if p.shape[0] == 440 else p[sl]; save("dn-" + k, crop(q, 100, 330, 260, 390)); R[k] = round(cam.psnr(np.clip(q, 0, 1), T[sl]), 1)
    return {"dn": R}
def kern(n=17):
    k = np.zeros((n, n)); 
    for t in np.linspace(0, 1, 400): y = n // 2 + (n // 2 - 1) * np.sin(2.2 * t - .7) * .8; x = 1 + t * (n - 3); k[int(round(y)), int(round(x))] += 1
    return nd.gaussian_filter(k, .5) / nd.gaussian_filter(k, .5).sum()
def c14():
    L = np.clip(cam.scene(), 0, 1.2); K = kern(); r = np.random.default_rng(0); P = np.zeros(L.shape[:2]); P[:17, :17] = K; P = np.roll(P, (-8, -8), (0, 1)); F = np.fft.fft2(P); con = lambda a, H: np.fft.ifft2(np.fft.fft2(a, axes=(0, 1)) * H[..., None], axes=(0, 1)).real; T = show(L); B = (330, 560, 220, 330); R = {}
    for s, n in ((.0005, "low"), (.01, "high")):
        b = con(L, F) + r.normal(0, s, L.shape); inv = con(b, np.conj(F) / np.maximum(np.abs(F) ** 2, 1e-8)); wi = con(b, np.conj(F) / (np.abs(F) ** 2 + (s / .12) ** 2 * 3)); rl = np.full_like(b, .3); bb = np.clip(b, 1e-4, None)
        for _ in range(30): rl = rl * con(bb / np.maximum(con(rl, F), 1e-4), np.conj(F))
        for k, p in (("blur", b), ("inverse", inv), ("wiener", wi), ("rl", rl)): q = show(np.clip(p, 0, 1.2)); save(f"db-{n}-{k}", big(crop(q, *B), 1)); R[f"{n}-{k}"] = round(cam.psnr(q, T), 1)
    save("db-kernel", big(K / K.max(), 12)[..., None].repeat(3, 2)); return {"db": R}
def c16():
    from sklearn.datasets import load_digits
    import cv2
    d = load_digits(); X = d.images / 16.; y = d.target; tr = np.arange(len(X)) % 5 != 0; low = lambda a: a.reshape(-1, 2, 4, 2, 4).mean((2, 4)) if a.ndim == 3 else a; lo = X.reshape(-1, 4, 2, 4, 2).mean((2, 4)); r = np.random.default_rng(0); lo = np.clip(lo + r.normal(0, .06, lo.shape), 0, 1); ex = []; A = lo[tr].reshape(-1, 16); wrong = 0; te = np.where(~tr)[0]
    for i in te: j = np.where(tr)[0][((A - lo[i].ravel()) ** 2).sum(1).argmin()]; bad = y[j] != y[i]; wrong += bad; ex.append((bad, i, j))
    pick = [e for e in ex if e[0]][:5] + [e for e in ex if not e[0]][:3]; out = [{"x": np.round(X[i], 2).tolist(), "lo": np.round(lo[i], 2).tolist(), "g": np.round(X[j], 2).tolist(), "y": int(y[i]), "z": int(y[j])} for _, i, j in pick]
    L = cam.scene(); T = (show(np.clip(L, 0, 1)) * 255).astype("uint8"); m = np.zeros(T.shape[:2], "uint8"); cv2.ellipse(m, (343, 478), (40, 42), 0, 0, 360, 255, -1); q = cv2.inpaint(T[..., ::-1].copy(), m, 7, cv2.INPAINT_TELEA)[..., ::-1] / 255.; B = (390, 220, 160, 240); save("in-before", big(crop(T / 255., *B), 2)); H = (T / 255.).copy(); H[m > 0] = [.72, .20, .18]; save("in-hole", big(crop(H, *B), 2)); save("in-after", big(crop(q, *B), 2)); return {"halluc": out, "wrong": [int(wrong), int(len(te))]}
def c17():
    from skimage.metrics import structural_similarity as ssim
    import io
    L = cam.scene(); T = crop(show(np.clip(L, 0, 1)), 230, 300, 320, 480); r = np.random.default_rng(0); goal = 26.; R = {}
    def solve(f, lo, hi):
        for _ in range(22): mid = (lo + hi) / 2; (lo, hi) = (mid, hi) if cam.psnr(np.clip(f(mid), 0, 1), T) > goal else (lo, mid)
        return np.clip(f(lo), 0, 1)
    n = r.normal(0, 1, T.shape)
    def jpg(q): b = io.BytesIO(); Image.fromarray((T * 255).astype("uint8")).save(b, "JPEG", quality=max(1, int(q))); return np.asarray(Image.open(b)) / 255.
    X = {"truth": T, "noise": solve(lambda s: T + s * n, 0, .5), "blur": solve(lambda s: nd.gaussian_filter(T, (s, s, 0)), 0, 12), "bright": solve(lambda s: T + s, 0, .5), "blocks": solve(lambda s: T * (1 - s) + s * big(T.reshape(40, 8, 60, 8, 3).mean((1, 3)), 8), 0, 1), "shift": solve(lambda s: shift(T, 0, s, order=1), 0, 12)}
    for k, p in X.items(): save("q-" + k, p); R[k] = [round(min(cam.psnr(p, T), 99), 1), round(float(ssim(T, p, channel_axis=2, data_range=1.)), 2)]
    return {"q": R}
def c18():
    import io; LU = np.array([.299, .587, .114])
    L = cam.scene(); T = cam.develop(cam.expose(L, 0, 100), 1., True); im = Image.fromarray((np.clip(T, 0, 1) * 255 + .5).astype("uint8")); R = []; raw = im.width * im.height * 10 / 8
    def one(fmt, **k): b = io.BytesIO(); im.save(b, fmt, **k); a = np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB")) / 255.; return len(b.getvalue()), round(cam.psnr(a @ LU, np.asarray(im) @ LU / 255.), 1), a
    R.append(["raw, 10 bits", round(raw / 1024), None]); R.append(["PNG", round(one("PNG")[0] / 1024), None])
    def at(fmt, goal=38.):
        lo, hi = 1, 100
        while hi - lo > 1: mid = (lo + hi) // 2; lo, hi = (lo, mid) if one(fmt, quality=mid)[1] >= goal else (mid, hi)
        s, p, _ = one(fmt, quality=hi); return s, p
    for f in ("JPEG", "WEBP", "AVIF"):
        try: s, p = at(f); R.append([f.replace("WEBP", "WebP") + ", 38 dB", round(s / 1024), p])
        except Exception as e: print(f, e)
    for q in (90, 30, 8): s, p, a = one("JPEG", quality=q); save(f"jpg-{q}", big(crop(a, 420, 740, 110, 165), 3), 92); R.append([f"JPEG, quality {q}", round(s / 1024), p])
    sdr = np.clip(cam.tone(L, 2.2, 3), 0, 1); hd = np.clip(L * 1.1, 0, 12); g = np.log2((hd @ [.2126, .7152, .0722] + 1 / 64) / (sdr @ [.2126, .7152, .0722] + 1 / 64)); g = np.clip(g, 0, 3.6) / 3.6; save("gm-sdr", resize(cam.srgb(sdr), 480)); save("gm-map", resize(np.repeat(g[..., None], 3, 2), 480)); save("gm-hdr", resize(cam.srgb(np.clip(hd / 12 * 2.4, 0, 1)), 480)); return {"files": R}

if __name__ == "__main__":
    ALL = {k[1:]: v for k, v in globals().items() if k[0] == "c" and k[1:].isdigit()}; want = [a for a in sys.argv[1:] if a in ALL]; IMG.mkdir(exist_ok=True, parents=True); TMP.mkdir(exist_ok=True)
    if len(want) == 1: r = ALL[want[0]](); (TMP / f"{want[0]}.json").write_text(json.dumps(r)); print(want[0], json.dumps(r)[:900]); sys.exit()
    todo = want or sorted(ALL); run = []
    while todo or run:
        while todo and len(run) < 4: k = todo.pop(0); run.append((k, subprocess.Popen([sys.executable, __file__, k])))
        k, p = run.pop(0); (p.wait() == 0) or print("FAILED", k)
    D = {}
    for f in sorted(TMP.glob("*.json")): D.update(json.loads(f.read_text()))
    (ROOT / "assets/js/data.js").write_text("/* Recorded by tools/make_images.py and tools/train_net.py. */\nV.D = " + json.dumps(D, separators=(",", ":")) + ";\n")
