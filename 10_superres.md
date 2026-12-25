---
title: Zoom and super-resolution
dek: Several slightly shifted pictures contain more detail than one. That is measurement, not magic. A net that enlarges a single picture does something else.
sum:
  - "A pixel grid can only show patterns that are at least two pixels wide. Finer ones appear as false, coarse ones: **aliasing**."
  - "If each frame is shifted by a part of a pixel, the frames together sample a finer grid. The trembling of the hand is enough."
  - "Measured on our scene, three times enlarged: one frame 26.9 dB, smoothly interpolated 27.5, from sixteen frames 31.4."
  - "The limit is the **lens**. Detail that it blurs away is in none of the frames."
  - "**Single-image** super-resolution adds typical detail from training. It may be wrong."
near:
  - { u: "vision/41_generative_vision", t: "Vision: Generative vision", w: "Where the detail of the other kind of zoom comes from." }
  - { u: "math/", t: "Mathematics", w: "Sampling and the Fourier transform." }
quiz:
  - { q: "On a tripod the merged zoom is less sharp than from the hand. Why?", a: "All the frames then sample the same points. There is less noise but no new detail. Phones on a tripod therefore move the lens or the sensor slightly on purpose." }
  - { q: "A sensor has pixels of 1 µm. What is the finest line pair it can resolve?", a: "2 µm wide: one pixel for the light line and one for the dark one. That is the Nyquist limit." }
  - { q: "Why does a crop from a 48-megapixel sensor count as optical quality at 2×?", a: "The middle quarter has 12 million real pixels, as many as an ordinary photo. Only the light per picture is less, a quarter." }
ten: |
  You look through a garden fence. Between the boards you see narrow strips of the neighbour's garden, and in between there is nothing. You cannot tell what is behind it.

  Now walk slowly along the fence. In each moment you only see strips, but always different ones. After a few steps you know the whole garden, although the fence never went away. When your hand trembles while taking a picture, the camera does just that: it looks past the fence from slightly different places.
try: "Hold a comb close in front of one eye and look at a printed line of text. Keep it still, then move it quickly to and fro. When can you read it?"
src: [wronski-sr, sr-blog, indigo, ntire-esr, ntire-mobile, pixel11, tensor-g5]
---

{% include pics.html l="sr-low~One frame, as the sensor saw it|sr-bicubic~Smoothly enlarged|sr-multi~From sixteen frames|sr-truth~The truth" %}

## The grid and the pattern

<div class="lab" data-lab="sub"></div>

24 pixels can represent 12 lines at most. If there are 15 in the scene, the pixels see something with 9 lines. This is not blur but a clean, false pattern, and in the single frame nobody can tell it from a true one. In several shifted frames the false pattern moves differently from the scene. That is the information.

<figure class="plate" data-fig="phase"><figcaption><b>Four frames, each moved by a part of a pixel,</b> fill a grid that is twice as fine.</figcaption></figure>

## Out of the frames

First the shifts must be known, to about a tenth of a pixel ([chapter 7](./07_burst.md)). Then every measured value is put where it was measured, and the fine grid is filled from its neighbours with weights:

```python
import numpy as np, cam
from scipy import ndimage as nd
fine = np.clip(cam.scene(), 0, 1)[420:600, 660:900].mean(2)       # cloth and letters
k, n = 3, 16; H, W = fine.shape; rng = np.random.default_rng(2)
moves = rng.uniform(0, k, (n, 2)); moves[0] = 0
frames = [nd.shift(fine, m, order=1, mode="nearest").reshape(H // k, k, W // k, k).mean((1, 3)) + rng.normal(0, .006, (H // k, W // k)) for m in moves]

for use in (1, 4, 16):
    num, den = np.zeros((H, W)), np.zeros((H, W)); yy, xx = np.mgrid[:H // k, :W // k]
    for f, (dy, dx) in list(zip(frames, moves))[:use]:
        y, x = np.round(yy * k + 1 - dy).astype(int), np.round(xx * k + 1 - dx).astype(int)
        ok = (y >= 0) & (x >= 0); np.add.at(num, (y[ok], x[ok]), f[ok]); np.add.at(den, (y[ok], x[ok]), 1)
    s = {1: 1.3, 4: .9, 16: .6}[use]; out = nd.gaussian_filter(num, s) / np.maximum(nd.gaussian_filter(den, s), 1e-6)
    print(f"{use:2} frames   {cam.psnr(cam.srgb(out)[6:-6, 6:-6], cam.srgb(fine)[6:-6, 6:-6]):.1f} dB   filled {np.mean(den > 0) * 100:3.0f}%")
```
```text
 1 frames   24.1 dB   filled  11%
 4 frames   25.1 dB   filled  44%
16 frames   26.0 dB   filled  77%
```

For the picture above there is one more step: enlarge the result, compute what each frame should have seen, and add the difference back a dozen times. This **back-projection** removes the blur of the wide pixels.

Google's paper on *Super Res Zoom* (2019) does this without any demosaicing, on the raw data. Because the frames are shifted, red sites land where green ones were before, so that every colour is measured everywhere. The weights follow the edges, so that nothing is averaged across them. On newer Pixels it is used for every normal picture as well.

<div class="note" markdown="1">
**What the lens allows.** A lens blurs each point into a small disc. At f/1.8 it is at least 2.4 µm wide for green light, because light bends at the opening. Pixels in phones are already smaller than 1 µm. So super-resolution mainly helps where groups of pixels were combined, with the coloured mosaic, and with lenses better than their sensor. No algorithm brings back what the lens has mixed together.
</div>

## From a single picture

Nets for **single-image super-resolution** learn from millions of pairs of small and large pictures. They know how eyelashes, brick walls and letters look. Among all large pictures that would fit the small one, they choose a likely one. That often looks excellent.

At the NTIRE competition 2026 there were separate rankings: for fidelity and for perceived quality at 4×, for efficiency, and for the first time for real pictures on a mobile chip, with speed measured on a MediaTek Dimensity 8400. There is a reason for the split: beyond a certain point you can be faithful or beautiful, not both ([chapter 17](./17_quality.md)).

| | Several frames | One frame, learned |
|---|---|---|
| Detail comes from | further measurements | other pictures |
| Can it be wrong? | noise, ghosts | yes, and convincingly |
| Limit | lens, movement | none, and that is the problem |
| Useful range | up to about 2× to 3× beyond the sensor | any, with falling truth |

## A zoom today

A phone with zoom from 0.5× to 100× combines everything. Two to four lenses with fixed focal lengths. Crops from the middle of the large sensor in between. Multi-frame merging on top. And at the very far end, a generative model: Google calls it *Pro Res Zoom* on the Pixel 10 Pro, a diffusion model with nearly a billion parameters that runs on the phone, from about 30× upward. The Pixel 11 Pro advertises 120×. Such pictures are marked as edited with AI. [Chapter 16](./16_generative.md) asks what they show.

<div class="pitfall" markdown="1">
**“Enhance!”** From 4 × 4 pixels nobody can read a number plate. A net will nevertheless write one, in clean type. For evidence, medicine and measurement only the left column of the table is allowed.
</div>
