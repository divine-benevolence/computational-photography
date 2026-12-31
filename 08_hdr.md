---
title: High dynamic range
dek: The window and the room at the same time. A single exposure cannot do it, two or three can, and with a trick even eight equal ones.
sum:
  - "Each exposure measures a different section of the brightness range. Divided by its time, each one gives the same light."
  - "**Merging into radiance** weights each value by how well it was measured. On our scene the median error is 0.03 stops."
  - "**Exposure fusion** skips this and picks the best parts of the finished pictures at several scales."
  - "**Underexposed bursts** avoid ghosts: all frames are equal, the shadows are rescued by averaging."
  - "Afterwards tone mapping or an HDR screen is needed. Capturing and displaying are two problems."
near:
  - { u: "quantization/02_number_formats", t: "Quantization: Number formats", w: "An exposure bracket is a floating-point number: mantissa from the converter, exponent from the exposure time." }
  - { u: "vision/20_segmentation_architectures", t: "Vision: Segmentation", w: "Phones expose sky and faces differently, by mask." }
quiz:
  - { q: "Two frames with 1/30 s and 1/500 s. A pixel has 0.02 of full scale in the short one. What should it have in the long one?", a: "0.02 × 500 / 30 ≈ 0.33. If the value is quite different, something has moved there." }
  - { q: "Why is a noisy value from the short frame ignored, if the long one is good there?", a: "Weights go by reliability. With 17 times the light the long frame has about four times the signal-to-noise ratio, so the short one would hardly contribute." }
  - { q: "When is a burst of equal frames better than a bracket?", a: "When things move. All frames can be compared with each other and aligned, and none is blurred by a long exposure." }
ten: |
  Three friends stand in front of a stage. One has sunglasses on, one has not, and the third has eyes like a cat. The first can see what is going on in the bright spotlight. The third sees what is happening in the dark corner. If each tells what they saw well, and keeps quiet about the rest, you get the whole story.

  Your phone does that with itself. It looks quickly with sunglasses, once normally, once for a long time with cat's eyes, and then puts the story together.
try: "Go from bright daylight into a dark room and look around at once, then again after five minutes. How many things do you see the second time that were not there the first time?"
src: [debevec, mertens, hasinoff-hdrplus, hdrplus-bracket, lofic-petapixel, bt2100]
---

{% include cmp.html a="hdr-single" b="hdr-merged" ta="One exposure" tb="Three, merged" c="On the left the window is lost. On the right it was measured with a sixty-fourth of the light of the longest frame." %}

{% include pics.html l="hdr-ev1~One stop longer: the shadows|hdr-ev-2~Two stops shorter|hdr-ev-5~Five stops shorter: the window" %}

## Merge into light

In linear light all is simple. Double exposure, double number. So each frame divided by its exposure is an estimate of the same light, and they are averaged with weights: zero for clipped values, little for very dark ones, much for good ones. Debevec and Malik showed this in 1997, for film.

```python
import numpy as np, cam
L = cam.scene(); evs = (1, -2, -5)
raw = [cam.normalize(cam.expose(L, ev, 100, seed=i)) for i, ev in enumerate(evs)]

num = den = 0
for ev, m in zip(evs, raw):
    t = 2.0 ** ev                                            # relative exposure
    good = np.where(m > 0.95, 1e-9 if ev == min(evs) else 0, np.minimum(1, m * 6 + 0.02))
    num = num + good * t * (m / t); den = den + good * t     # more light, more weight
light = num / den

truth = np.take_along_axis(np.clip(L @ np.linalg.inv(cam.CCM).T, 0, None) * cam.CAST, cam.bayer(*light.shape)[..., None], 2)[..., 0] * 0.8
for name, est in (("one frame", raw[1] / 0.25), ("three frames", light)):
    e = np.abs(np.log2((np.clip(est, 0, None) + 1e-4) / (truth + 1e-4)))
    print(f"{name:13} clipped {np.mean(e > 0.8 if name == 'one frame' else raw[2] >= 0.95) * 100:4.1f}%   median error {np.median(e):.3f} stops, 99% below {np.percentile(e, 99):.2f}")
print("range of the scene: %.0f to 1" % (np.percentile(truth, 99.9) / np.percentile(truth, 0.1)))
```
```text
one frame     clipped  9.6%   median error 0.098 stops, 99% below 2.55
three frames  clipped  0.0%   median error 0.030 stops, 99% below 0.24
range of the scene: 23569 to 1
```

<figure class="plate" data-fig="brackets"><figcaption><b>Three frames, three sections.</b> Where two overlap, the longer one is better, because it has collected more light.</figcaption></figure>

<div class="lab" data-lab="ev"></div>

<details class="walk" id="walk-hdr" data-walk="media/hdr"><summary>HDR: one picture out of three exposures</summary></details>

## Without the detour

**Exposure fusion** (Mertens and others, 2007) takes the finished pictures and gives each pixel a mark: is it well exposed, has it contrast, has it colour? Then it averages by these marks. If you did it pixel by pixel, you would see seams. So it averages in a pyramid: coarse structures with soft transitions, fine ones with sharp ones.

{% include pics.html l="hdr-merged~Merged into light, then tone-mapped locally|hdr-fusion~Exposure fusion, from the same three frames" %}

The result cannot be used for measuring, since it is no longer proportional to the light. In return there is no tone curve to choose.

## Ghosts, and how to avoid them

Between the long and the short frame, leaves move and people walk. Then the frames contradict each other, and the merge makes transparent figures. There are three ways out:

1. **Equal, short frames.** HDR+ takes a burst in which even the sky does not clip, and brightens the shadows after averaging. Eight frames give three stops more in the shadows.
2. **Equal frames plus one long one.** Pixel phones have done this since 2021: the long frame is only used for the shadows and only where it agrees with the others.
3. **All at once.** Sensors that read a pixel with two amplifications, or with an [overflow capacitor](./02_sensor.md). Then nothing can move between the exposures at all.

<div class="note" markdown="1">
**Faces in the sun.** Since about 2018 phones have looked for sky, skin and hair with a small [segmentation net](https://divine-benevolence.github.io/vision/04_semantic_segmentation.html) and have treated each on its own: denoise the sky, spare the skin, sharpen the hair. The masks are small and are fitted to the edges of the picture with a guided filter.
</div>

<div class="pitfall" markdown="1">
**Clipped in one colour only.** In lamplight red reaches its limit first. If the pixel is used all the same, the lamp turns pink or yellow. Clipping has to be checked before white balance and in all three colours, and then either all of them are discarded or none.
</div>
