#!/usr/bin/env python3
"""Train code/tiny.py on three public photographs (skimage: coffee, chelsea, rocket), test it on the still life, quantize it.
Writes code/tiny.pt, a picture and tools/.data/net.json. A second number sets the width and only records the scores (used for the size comparison)."""
import json, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
import numpy as np, torch, cam, skimage.data as sd
from tiny import Tiny
from make_images import save, crop
C = int(sys.argv[2]) if len(sys.argv) > 2 else 24; torch.manual_seed(0); torch.set_num_threads(4 if C == 24 else 1); S = .10; T = [torch.tensor(getattr(sd, n)()[..., :3] / 255., dtype=torch.float32).permute(2, 0, 1) for n in ("coffee", "chelsea", "rocket")]
truth = np.clip(cam.srgb(np.clip(cam.scene(), 0, 1)), 0, 1); rng = np.random.default_rng(0); noisy = np.clip(truth + rng.normal(0, S, truth.shape), 0, 1); tt = lambda a: torch.tensor(a, dtype=torch.float32).permute(2, 0, 1)[None]; sl = np.s_[200:640]
def test(n, f=lambda y: y):
    with torch.no_grad(): o = f(n(tt(noisy)))[0].permute(1, 2, 0).numpy()
    return round(cam.psnr(np.clip(o, 0, 1)[sl], truth[sl]), 2), o
n = Tiny(C); steps = int(sys.argv[1]) if len(sys.argv) > 1 else 2600; opt = torch.optim.AdamW(n.parameters(), lr=2e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); cur = [[0, test(n)[0]]]; t0 = time.time()
for s in range(1, steps + 1):
    b = []
    for _ in range(16): im = T[torch.randint(3, (1,)).item()]; y, x = (torch.randint(0, d - 48, (1,)).item() for d in im.shape[1:]); p = im[:, y:y + 48, x:x + 48]; p = p.flip(2) if torch.rand(1) < .5 else p; p = p.transpose(1, 2) if torch.rand(1) < .5 else p; b.append(p[torch.randperm(3)] * (.4 + .6 * torch.rand(1)))
    c = torch.stack(b); loss = (n((c + S * torch.randn_like(c)).clamp(0, 1)) - c).abs().mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if s % (steps // 13) == 0: cur.append([s, test(n)[0]]); print(cur[-1], round(time.time() - t0), flush=True)
n.eval(); C == 24 and torch.save(n.state_dict(), ROOT / "code/tiny.pt"); full, out = test(n)
def quant(bits, per_channel=True):
    q = Tiny(C); q.load_state_dict(n.state_dict()); act = {}
    def hook(m, i, o): act[m] = max(act.get(m, 0), float(o.abs().max()))
    hs = [m.register_forward_hook(hook) for m in n.modules() if isinstance(m, torch.nn.Conv2d)]; test(n); [h.remove() for h in hs]; a = [act[m] for m in n.modules() if isinstance(m, torch.nn.Conv2d)]; top = 2 ** (bits - 1) - 1
    for m, r in zip([m for m in q.modules() if isinstance(m, torch.nn.Conv2d)], a):
        w = m.weight.data; s = w.abs().amax(dim=(1, 2, 3), keepdim=True) / top if per_channel else w.abs().max() / top; m.weight.data = (w / s).round().clamp(-top, top) * s; sa = r / 127; m.register_forward_hook(lambda _, __, o, sa=sa: (o / sa).round().clamp(-127, 127) * sa)
    return test(q)[0]
R = {"params": sum(p.numel() for p in n.parameters()), "curve": cur, "fp32": full, "int8": quant(8), "int8_tensor": quant(8, False), "int4w": quant(4)}
R["macs_per_px"] = round(sum((m.weight.numel()) for m in n.modules() if isinstance(m, torch.nn.Conv2d)) / 4)
(ROOT / "tools/.data").mkdir(exist_ok=True)
if C != 24: (ROOT / f"tools/.data/size{C}.txt").write_text(json.dumps({k: v for k, v in R.items() if k != "curve"})); print(C, R); sys.exit()
save("dn-net", crop(np.clip(out, 0, 1)[sl], 100, 330, 260, 390)); (ROOT / "tools/.data").mkdir(exist_ok=True); R["sizes"] = sorted([json.loads(f.read_text()) for f in (ROOT / "tools/.data").glob("size*.txt")] + [{k: v for k, v in R.items() if k != "curve"}], key=lambda q: q["params"]); (ROOT / "tools/.data/net.json").write_text(json.dumps({"net": R})); print(R)
