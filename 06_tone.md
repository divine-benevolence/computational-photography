---
title: Tone
dek: Outside the window it is a thousand times brighter than under the table, and paper or an ordinary screen can show perhaps a hundred to one. Tone mapping decides who gets how much of the little room there is.
sum:
  - "A scene easily spans 14 stops, an ordinary picture shows 6 to 8. Something has to give."
  - "A **global** curve treats equal values equally. It is safe, and it costs contrast."
  - "A **local** method brightens the dark regions and darkens the bright ones, and leaves the small differences within them alone."
  - "It needs a guide that is smooth but stops at edges, otherwise glowing **halos** appear."
  - "**Gamma** is something else: a way of storing light economically in 8 bits. It does not change the picture."
near:
  - { u: "quantization/16_nonuniform_and_codebook", t: "Quantization: Non-uniform steps", w: "Gamma is a non-uniform quantizer, designed for the eye." }
  - { u: "quantization/02_number_formats", t: "Quantization: Number formats", w: "Floating point also spends its bits by ratio." }
quiz:
  - { q: "You raise the shadows with a global curve. What happens to the highlights?", a: "Less of the output range is left for them, so their contrast falls. A curve can only move room around, not create it." }
  - { q: "Where do halos come from?", a: "The local brightness was estimated with a blur that reaches across an edge. Near a bright window the wall counts as bright and is darkened too much, a little further away it is not." }
  - { q: "Why does gamma allow 8 bits where linear light needs 12 or more?", a: "Eyes notice ratios. Linear steps are far too coarse in the dark and needlessly fine in the light. The curve makes them even for the eye." }
ten: |
  You want to draw a giraffe and a mouse on the same sheet. If you draw both to scale, the mouse is a dot. If you draw the mouse large, the giraffe does not fit.

  Painters have a trick. They draw the giraffe a little smaller and the mouse a little larger, so that you can see the spots of the one and the whiskers of the other. Your phone does the same with light. The window is made darker, the corner of the room brighter. If you overdo it, it looks strange, because everybody knows that a mouse is not as large as a giraffe.
try: "In the evening, take a picture towards a bright window from inside the room. Tap once on the window and once on the darkest corner. What does the phone sacrifice each time?"
src: [reinhard, guided, hdrnet, mertens, srgb-w3c, hasinoff-hdrplus, indigo]
---

{% include pics.html l="tone-clip~Exposed for the room|tone-dark~Exposed for the window|tone-global~One curve for all|tone-local~Locally adapted" %}

<figure class="plate" data-fig="hist"><figcaption><b>How the light of our scene is spread.</b> Each step to the right is twice as bright. The city behind the window lies 20 times above white paper on the table.</figcaption></figure>

## One curve

The simplest honest method is by Reinhard and others from 2002: `x / (1 + x)`. Small values stay as they are, large ones approach 1 and never reach it. In practice a white point is added, the value that should become pure white.

```python
import numpy as np, cam
x = np.array([0.02, 0.18, 1.0, 4.0, 14.0])
print("light                 ", x)
print("cut off               ", np.minimum(x, 1))
print("rolled off, white = 14", cam.tone(x, a=2.0, white=14).round(3))
contrast = lambda f, v: np.log2(f(v * 1.1) / f(v)) / np.log2(1.1)
print("contrast kept         ", np.array([contrast(lambda q: cam.tone(q, 2.0, 14), v) for v in x]).round(2))
```
```text
light                  [ 0.02  0.18  1.    4.   14.  ]
cut off                [0.02 0.18 1.   1.   1.  ]
rolled off, white = 14 [0.038 0.265 0.668 0.898 1.   ]
contrast kept          [0.96 0.73 0.33 0.12 0.07]
```

The last line shows the price. In the dark areas a difference of 10% stays nearly 10%, at the top only a fraction of it is left. Everything is visible, but the sky has gone flat.

<div class="lab" data-lab="curve"></div>

## Different places, different exposure

A darkroom printer holds a hand between the lamp and the paper to keep the shadows from going black. The computational version of this separates the picture into two layers:

1. Take the logarithm of the brightness.
2. Smooth it strongly. This is the **base**: how bright is it around here?
3. What remains is the **detail**: texture, the grain of the wood, letters.
4. Compress the base, leave the detail as it is, and add them again.

Everything depends on step 2. A plain blur reaches across edges, and then a glow surrounds the window. The smoothing has to stop at large steps. The **guided filter** by He, Sun and Tang does this with nothing but box averages: where the variance is small it smooths, where it is large it leaves things alone.

```python
import numpy as np
from scipy.ndimage import uniform_filter1d as mean
x = np.repeat([0.0, 0.0, 5.0, 5.0], 25) + np.random.default_rng(0).normal(0, 0.1, 100)    # brightness in stops: room, window
box = lambda a: mean(a, 17)
m, v = box(x), box(x * x) - box(x) ** 2
a = v / (v + 0.35); guided = box(a) * x + box(m - a * m)
print("beside the edge   truth 0.0   blur %.2f   guided %.2f" % (box(x)[46], guided[46]))
print("in the area       grain %.3f  blur %.3f  guided %.3f" % (x[5:35].std(), box(x)[10:35].std(), guided[10:35].std()))
```
```text
beside the edge   truth 0.0   blur 1.53   guided 0.22
in the area       grain 0.082  blur 0.011  guided 0.013
```

Four samples from the edge, the blur is off by more than one stop. The guided filter is almost right there, and in the smooth area it removes the grain nearly as well.

Google's **HDRnet** of 2017 went a step further: a small net looks at a tiny version of the picture and predicts a grid of simple corrections, which are then applied at full resolution. Local tone mapping from taste, learned from the hands of photographers, in real time on a phone.

<div class="pitfall" markdown="1">
**“HDR look”.** If the base is compressed too much, shadows are as bright as lights, and the picture looks flat and artificial. A room without shadows has no depth. In 2025 Adobe's camera app Indigo was built on purpose with weaker local tone mapping and less sharpening, and its authors name exactly this as the reason.
</div>

## Gamma is packing

<figure class="plate" data-fig="gamma"><figcaption><b>Seventeen steps each.</b> Above, each step adds the same light, and nearly all the difference seems to happen on the left. Below, the steps are even for the eye. Both rows are correct descriptions of the same range.</figcaption></figure>

```python
import numpy as np, cam
dark = np.geomspace(1 / 1000, 1 / 4, 2000)                  # shadows to midtones
for name, enc, dec in (("8 bits, linear", lambda x: x, lambda y: y), ("8 bits, sRGB curve", cam.srgb, lambda y: np.where(y <= .04045, y / 12.92, ((y + .055) / 1.055) ** 2.4))):
    back = dec(np.round(enc(dark) * 255) / 255); err = np.abs(back / dark - 1)
    print(f"{name:20} worst step {err.max() * 100:5.1f}%   on average {err.mean() * 100:4.1f}%")
```
```text
8 bits, linear       worst step 100.0%   on average 22.1%
8 bits, sRGB curve   worst step  14.3%   on average  1.9%
```

Screens undo the curve again. So it is invisible, unless someone forgets it. HDR formats use other curves (PQ and HLG) that cover more stops with 10 bits; [chapter 18](./18_files.md) has more.
