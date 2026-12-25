---
title: Night
dek: Night mode is a burst with patience. Before the shot it measures how much moves, and divides a few seconds of time into frames that are just short enough.
sum:
  - "**Motion metering**: the phone measures how fast the picture moves, and chooses the longest frame time that does not blur."
  - "A steady hand gives a few long frames, a trembling one or a dancing person gives many short ones."
  - "On our scene with 1/128 of the light: one frame 14.7 dB, a long blurred exposure 17.6, sixteen merged frames 22.7, with the colour noise removed 24.8."
  - "Colour noise disturbs more than brightness noise and can be smoothed more, because the eye sees colour less sharply."
  - "White balance and tone need their own rules at night. A picture that looks like day is wrong, even if it is clean."
near:
  - { u: "vision/10_optical_flow", t: "Vision: Optical flow", w: "The measurement behind motion metering." }
  - { u: "machine-learning/", t: "Machine Learning", w: "Regression on histograms, as in learned white balance." }
quiz:
  - { q: "A phone on a tripod allows 1 s per frame, in the hand 1/8 s. Both collect 4 s in total. Which picture is better, and why?", a: "The one from the tripod. The light is the same, but it has 4 readouts instead of 32, and in extreme darkness read noise counts." }
  - { q: "Why does smoothing the colour differences cost so little sharpness?", a: "The eye resolves brightness several times finer than colour. Video and JPEG use the same fact and store colour at a half or a quarter of the resolution." }
  - { q: "Why is a net used for white balance at night?", a: "Night lamps are extreme and mixed: sodium, coloured LEDs, screens. The assumptions of the simple rules are violated there, and noise and clipping disturb the average." }
ten: |
  At night you cannot see much at once. But if you stand still and wait, the shapes come slowly: first the tree, then the bench, then the cat on it.

  The phone does that too. It looks at the dark garden again and again, perhaps fifteen times, for a third of a second each. In each look there is very little, and almost everything is sprinkles. But it puts the looks on top of each other, shifts them so that they fit, and slowly the bench appears, then the cat. If the cat runs away in the middle of it, there will be a small smudge.
try: "In the evening, take a picture with night mode once in your hand and once with the phone leaning against a book. Watch how many seconds it suggests each time."
src: [liba-night, nightsight-blog, astro-blog, ffcc, sid, indigo, pixel11]
---

{% include cmp.html a="night-single" b="night-clean" ta="One frame" tb="Sixteen, merged" c="The same exposure time for each frame. Only a few electrons per pixel arrived in each of them." %}

{% include pics.html l="night-single~A single short frame|night-long~One long exposure with a trembling hand|night-merged~Sixteen short ones, merged|night-clean~The same with colour noise smoothed" %}

<figure class="plate" data-fig="zsl"><figcaption><b>Two ways of using time.</b> By day the phone uses the past, at night the future.</figcaption></figure>

## How long may a frame be?

Before you press, the phone compares successive frames and the gyroscope. From this it knows how many pixels the picture moves per second, and it knows how many are acceptable. This gives the frame time. Google's paper on Night Sight (2019) calls it **motion metering**. For a hand-held sky the blog post gives 15 frames of a third of a second, five seconds in total. On a tripod in astrophotography mode it is up to 15 frames of 16 seconds.

```python
def plan(pixels_per_second, patience=5.0, blur=2.5, longest=1.0, shortest=1 / 60):
    t = min(longest, max(shortest, blur / pixels_per_second)) if pixels_per_second else longest
    return t, min(300, max(1, int(patience / t)))

electrons_per_second = 12                                           # in a grey pixel: a dim street
for who, speed in (("tripod", 0), ("steady hand", 6), ("trembling", 25), ("child running", 150)):
    t, n = plan(speed); e = electrons_per_second * t
    one = e / (e + 5.8) ** 0.5; all_ = e * n / (e * n + 5.8 * n) ** 0.5
    print(f"{who:14} {n:3} x {t:5.3f} s   one frame {one:4.1f}   merged {all_:4.1f}")
```
```text
tripod           5 x 1.000 s   one frame  2.8   merged  6.4
steady hand     12 x 0.417 s   one frame  1.5   merged  5.3
trembling       50 x 0.100 s   one frame  0.5   merged  3.2
child running  300 x 0.017 s   one frame  0.1   merged  1.4
```

All four rows collect light for nearly the same time. Yet the last one is much worse, because with 0.2 electrons per frame the read noise dominates. That is the price of short frames, and it explains why the phone shows you a longer time as soon as you lean it against something.

<div class="lab" data-lab="night"></div>

## What remains after merging

The rest of the noise is mostly coloured: red and blue have fewer photons, white balance amplifies them, and the colour matrix mixes them. The remedy is simple. Split the picture into brightness and colour differences, smooth the brightness a little and the colours a lot:

```python
import numpy as np, cam
from scipy import ndimage as nd
L = cam.scene(); truth = cam.srgb(np.clip(L, 0, 1)); sl = np.s_[250:600, 40:900]
x = sum(np.minimum(cam.demosaic(cam.normalize(cam.expose(L, -7, 6400, seed=i))) / cam.CAST, 1) for i in range(16)) / 16   # tripod
G = lambda a, s: nd.gaussian_filter(a, s)
out = lambda y: np.clip(cam.srgb(cam.color_correct(y) * 2), 0, 1)
both = np.stack([G(x[..., c], 0.7) for c in range(3)], 2)
split = np.stack([G(x[..., c] - x[..., 1], 3) + G(x[..., 1], 0.7) for c in range(3)], 2)
for name, y in (("merged", x), ("a little smoothed", both), ("colour smoothed more", split)): print(f"{name:21} {cam.psnr(out(y)[sl], truth[sl]):.1f} dB")
```
```text
merged                21.7 dB
a little smoothed     23.4 dB
colour smoothed more  24.9 dB
```

## Night should look like night

A clean, bright picture of a dark street looks like a bad daytime photo. Painters solved this long ago: night is dark at the edges, has deep shadows, a few bright lights, and a hint of blue. Night Sight therefore keeps part of the shadows dark on purpose and uses its own white balance, trained on night pictures with corrected colours.

## What nets add

In 2018 *Learning to See in the Dark* showed that a net can turn a single, extremely underexposed raw picture into a usable one, if you train it with pairs of short and long exposures. That was the start of learned raw processing. Today the two are combined: first merge, then a net on the clean, linear result. Phones have become faster by this as well: a stronger model needs fewer frames. On the Pixel 11 the function is called *Instant Night Sight*.

<div class="pitfall" markdown="1">
**Train with real noise.** Noise added to finished sRGB pictures looks different from noise that has gone through demosaicing, matrix and tone curve. There it is coloured, spotty, and strongest in the shadows. Either add it in the raw domain and send it through the pipeline, as in *Unprocessing* (2019), or measure your sensor.
</div>
