---
title: Colour from a mosaic
dek: Silicon cannot tell red from blue. So each pixel gets a coloured filter, sees one colour only, and the other two are computed. Two thirds of all the values in a photograph have never been measured.
sum:
  - "Each pixel sits behind a red, a green or a blue filter. In the **Bayer pattern** half are green, a quarter each red and blue."
  - "**Demosaicing** estimates the two missing values from the neighbours."
  - "Averaging alone blurs edges and gives coloured fringes. Good methods use the fact that the three colours nearly always have their edges in the same place."
  - "Measured here: copying 22.5 dB, averaging 25.9, averaging with a correction 27.0."
  - "Fine regular patterns can produce colours that are not there: **moiré**."
near:
  - { u: "vision/17_cnn_fundamentals", t: "Vision: CNN fundamentals", w: "Demosaicing is a small convolution with fixed weights." }
  - { u: "vectorization/07_memory_layout", t: "Vectorization: Memory layout", w: "Planes or interleaved? For raw data the question comes up at once." }
quiz:
  - { q: "Why are there twice as many green pixels as red ones?", a: "The eye sees fine detail mainly in brightness, and brightness consists largely of green. More green samples mean a sharper picture where it counts." }
  - { q: "Why must white balance be applied before the correction with the other colour?", a: "The correction supposes that a step in red is about as large as the step in green. In the raw numbers a grey edge is half as high in red as in green, so the correction would be wrong." }
  - { q: "Which advantage does a burst have over any demosaicing method?", a: "The hand moves between the frames, so that a point falls on a red site once and on a green one the next time. The missing colours are then measured instead of estimated." }
ten: |
  Imagine a huge wall of windows. Behind every window sits a child who only sees one colour, because the glass is coloured: red, green or blue. Each child calls out how bright it is. The picture is made from these calls.

  But for each window we need all three colours. So the child behind the green window asks the neighbours: how much red do you see, how much blue? Mostly the answer is right, because the neighbours look at nearly the same thing. Only at the edge of something, where the neighbour already looks past it, is the answer wrong.
try: "Look at a white part of a screen through a drop of water. The drop works as a magnifying glass, and you can see that white is made of red, green and blue dots."
src: [bayer, malvar, hasinoff-hdrplus, wronski-sr, delbracio-tour, skimage]
---

{% include pics.html l="dm-mosaic~What the sensor delivers|dm-nearest~Copy the neighbour|dm-linear~Average the neighbours|dm-malvar~Average, corrected|dm-truth~The truth" %}

This is a piece of cloth with raised letters, enlarged four times. On the far left you see the measured values. From them all the others were computed. No method reaches the truth here, because the pattern of the cloth is nearly as fine as the mosaic.

<figure class="plate" data-fig="cfa"><figcaption><b>Colour filter patterns.</b> Phones with many megapixels group equal filters, so that neighbouring pixels can be added in the dark without mixing colours.</figcaption></figure>

## The simple way

For a missing green value take the average of the four green neighbours, for red and blue likewise. As a convolution:

```python
import numpy as np, cam
from scipy import ndimage as nd
truth = cam.srgb(np.clip(cam.scene(), 0, 1))
m = cam.normalize(cam.expose(cam.scene(), noise=False)); c = cam.bayer(*m.shape)
K = {1: np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4, 0: np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4}; K[2] = K[0]

simple = np.stack([nd.convolve(np.where(c == i, m, 0), K[i], mode="mirror") for i in range(3)], 2)
finish = lambda x: cam.srgb(cam.color_correct(cam.white_balance(x)))
part = np.s_[262:600, 600:950]
print("measured values:", (c == 0).mean(), (c == 1).mean(), (c == 2).mean(), "of the red, green and blue ones")
print("average          %.1f dB" % cam.psnr(np.clip(finish(simple), 0, 1)[part], truth[part]))
print("with correction  %.1f dB" % cam.psnr(np.clip(finish(cam.demosaic(m)), 0, 1)[part], truth[part]))
```
```text
measured values: 0.25 0.5 0.25 of the red, green and blue ones
average          25.9 dB
with correction  27.0 dB
```

PSNR in decibels compares with the truth: every 3 dB more means half the squared error ([chapter 17](./17_quality.md)).

## Use what you know about the world

<figure class="plate" data-fig="malvar"><figcaption><b>One of the filters by Malvar, He and Cutler, 2004.</b> Add up the products, divide by 8, done. Five by five values, and only 9 of them are not zero.</figcaption></figure>

At a red site we do not know the green value, but we do know the red one exactly. If red is brighter here than in the surroundings, then green very probably is as well, since most edges are edges of brightness. This is one line more in the formula, and in our picture it gives one decibel.

<div class="lab" data-lab="mosaic"></div>

Better methods first decide whether an edge runs horizontally or vertically and average along it, never across. Still better ones are [learned](./15_learned.md). They usually do denoising and demosaicing in one go, because noise that has been spread over its neighbours by demosaicing is harder to remove.

<div class="pitfall" markdown="1">
**The order matters.** All of this presumes that the colours rise and fall together. In raw data, a grey surface has three different values: about 0.52, 1 and 0.60 in our sensor. If you apply the correction without white balance, you get worse results than without any correction. This guide fell into that trap at first, too.
</div>

<details class="walk" id="walk-demosaic" data-walk="media/demosaic"><summary>Demosaicing: two thirds of every photo are guessed</summary></details>

## Moiré

If a pattern repeats about as fast as the mosaic, a red pixel may always meet a light thread and a blue one always a dark one. The computation then concludes that there is something reddish here. Large cameras used to have a thin filter in front of the sensor that blurs slightly on purpose. Phones rely on their lenses being just unsharp enough, and on a hand that is never still.

That last point is the best way out. If you have several frames, slightly moved against each other, then each point has been seen by each colour at some time. Google's zoom has worked like this since 2018 and does without demosaicing altogether: [chapter 10](./10_superres.md).
