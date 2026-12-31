---
title: Align and merge
dek: Instead of one good picture the phone takes eight bad ones and makes a good one out of them. This is the most important idea in phone photography, and the difficult part is not the averaging.
sum:
  - "Averaging `n` frames divides the noise by `√n`, as if the lens had `n` times the area."
  - "First the frames must be **aligned**, to parts of a pixel, and separately for each small tile."
  - "Then they are **merged with suspicion**: where a frame differs from the reference by more than noise allows, it counts less."
  - "On our scene with a rolling ball: single frame 20.2 dB, plain average 20.0, aligned 24.4, aligned with suspicion 24.9."
  - "The frames are underexposed on purpose, so that nothing clips."
near:
  - { u: "vision/10_optical_flow", t: "Vision: Optical flow", w: "The general form of alignment: a vector for each pixel." }
  - { u: "vectorization/14_explicit_simd", t: "Vectorization: SIMD", w: "How sums of absolute differences reach billions per second." }
  - { u: "metrics/", t: "Metrics", w: "PSNR and its relatives." }
quiz:
  - { q: "Eight frames were merged. By how much did the noise fall, in stops of light?", a: "By √8 ≈ 2.8. That corresponds to eight times the light, or three stops." }
  - { q: "Why not simply expose eight times as long?", a: "The highlights would clip and the hand would blur the picture. The burst keeps both under control, because each frame is short." }
  - { q: "The merged picture shows a moving car as noisy, the street as clean. Is this a fault?", a: "No. For the car the frames do not agree, so the algorithm used only the reference there. A little noise is better than four transparent cars." }
ten: |
  Ten children draw the same house from memory. Each picture has mistakes: one window too many, a crooked chimney, a smudge. If you put all ten on top of each other and hold them against the light, the mistakes become pale, because each child made different ones. What all of them drew stands out.

  But the sheets must lie exactly on top of each other. And if a cat ran past while they were drawing, there are ten pale cats in the picture. So for the cat you look at one single sheet only.
try: "Draw the same star on five thin sheets of paper with your eyes closed. Lay them on top of each other at the window. First carelessly, then so that the middles match. What changes?"
src: [hasinoff-hdrplus, hdrplus-data, delbracio-tour, lucas-kanade, indigo, pixel-frames, wronski-sr]
---

{% include pics.html l="burst-single~One of eight frames|burst-naive~Averaged as they are|burst-aligned~Aligned, averaged|burst-robust~Aligned, merged with suspicion" %}

The scene has a thirty-second of the usual light, the hand trembles, and a yellow ball rolls across the table. The four pictures contain the same eight frames, apart from the first.

<figure class="plate" data-fig="sqrt"><figcaption><b>The first frames bring the most.</b> From 1 to 4 frames the noise is halved, from 4 to 16 once more.</figcaption></figure>

## Frames that are already there

By day you do not notice any of this. The camera records constantly while the app is open and keeps the latest frames in a ring. When you press the button, it takes the ones from just before. Google described this in 2016 under the name **HDR+**: up to eight raw frames, all with the same short exposure, underexposed so that the sky does not clip. Adobe's app Indigo (2025) takes up to 32.

Why the same exposure for all? Because equal frames are easiest to compare. A long and a short one differ in noise, blur and clipping, and every one of these differences disturbs the alignment.

## Aligning

The question is: by which shift does a tile of 16 × 16 pixels fit best onto the other frame? Trying out all shifts in full resolution would be too much. So one starts coarse.

<figure class="plate" data-fig="align"><figcaption><b>From coarse to fine.</b> On a small version of the picture a shift of 30 pixels is only 2. Each finer level only has to correct.</figcaption></figure>

If the whole frame moves by the same amount, there is a shortcut. A shift changes only the phase in the Fourier transform. Divide the two spectra, transform back, and a single bright point appears where the shift is:

```python
import numpy as np, cam
from scipy import ndimage as nd
light = cam.scene()[180:600, 200:760] / 32                       # five stops too dark
moved = np.stack([nd.shift(light[..., c], (5.3, -7.8), order=1, mode="nearest") for c in range(3)], 2)
a, b = [nd.gaussian_filter(cam.demosaic(cam.normalize(cam.expose(np.clip(x, 0, None), 0, 3200, seed=i)))[..., 1], 1.5) for i, x in enumerate((light, moved))]

w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
F = np.fft.fft2((b - b.mean()) * w) * np.conj(np.fft.fft2((a - a.mean()) * w))
peak = np.fft.ifft2(F / (abs(F) + 1e-9)).real
y, x = np.unravel_index(peak.argmax(), peak.shape)
fine = lambda q: 0.5 * (q[0] - q[2]) / (q[0] - 2 * q[1] + q[2])   # parabola through three points
dy = y + fine(peak[[y - 1, y, y + 1], x]); dx = x + fine(peak[y, [x - 1, x, (x + 1) % peak.shape[1]]])
print("true shift 5.3, -7.8   found %.1f, %.1f" % (dy, dx - peak.shape[1]))
```
```text
true shift 5.3, -7.8   found 5.4, -7.6
```

Two extremely noisy frames, and the shift is right to within a quarter of a pixel. The noise is random and different in each frame; the picture is the same.

In reality the hand also turns, near things move more than distant ones, and people walk about. That is why each tile gets its own shift. The gyroscope supplies a first guess.

## Merging with suspicion

Alignment is sometimes wrong. A robust merge takes this for granted. For each spot it asks: is the difference to the reference larger than noise can explain? The noise is known exactly, from [chapter 2](./02_sensor.md).

```python
import numpy as np
def weight(difference, noise, trust=2.5):
    return np.clip(1.5 - np.abs(difference) / (trust * noise), 0, 1)     # 1: belongs here, 0: something else

frames = np.array([20.0, 21.5, 18.9, 20.4, 47.0, 19.2])                  # one pixel; in frame 5 something walked past
w = weight(frames - frames[0], noise=1.5)
print("weights      ", w.round(2))
print("plain average", frames.mean().round(1), "  with suspicion", ((w * frames).sum() / w.sum()).round(1))
```
```text
weights       [1. 1. 1. 1. 0. 1.]
plain average 24.5   with suspicion 20.0
```

{% include shot.html i="burst-weights" c="<b>How many frames were used where.</b> White means all eight. At the ball itself only the reference counts, and along its path the frame it was in is left out, and in a few places at strong edges, where the alignment is not exact." %}

<div class="lab" data-lab="mergelab"></div>

HDR+ does this in the frequency domain, tile by tile: each frequency is averaged as far as the frames agree in it. Newer systems merge directly onto a fine grid and thereby get [resolution for free](./10_superres.md).

<div class="note" markdown="1">
**What this has to do with networks.** Merging a burst raises the information in the input; a net can only use what is in it. When you are planning a denoising net, ask first whether you can get a second frame. One more frame is worth as much as a net several times the size, and it does not hallucinate.
</div>

<div class="pitfall" markdown="1">
**The reference decides.** All others are aligned to one frame. If it is blurred, the result is blurred. So the sharpest of the first few is chosen, measured for instance by the strength of its gradients.
</div>

<details class="walk" id="walk-burst" data-walk="media/burst"><summary>Burst merging: many short frames, one clean picture</summary></details>
