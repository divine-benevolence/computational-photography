---
title: White balance and colour
dek: A white shirt is white by candlelight and in the shade. For us. A sensor measures something orange once and something blue the next time, and has to guess what the lamp did and what the shirt did.
sum:
  - "Your visual system removes the colour of the light. The camera has to estimate it and divide it out: **white balance**, two factors."
  - "Simple rules go far. On our scene in lamplight **grey world** misses by 2.4°, **brightest is white** by 4.0°; doing nothing by 27.5°."
  - "A 3 × 3 **matrix** then translates from the colours of this sensor to those of a screen. It lowers the mean colour error here from 14.2 to 1.2."
  - "A **colour space** says what a triple of numbers means. sRGB, Display P3 and Rec. 2020 give different colours for the same numbers."
  - "Correct is not the same as beautiful, and skin tones need care for everyone."
near:
  - { u: "vision/33_data_augmentation", t: "Vision: Data augmentation", w: "Why colour jitter makes models robust against bad white balance." }
  - { u: "math/", t: "Mathematics", w: "Matrices as changes of basis. Here is one you can see." }
quiz:
  - { q: "When does the grey-world rule fail?", a: "When the scene has a dominant colour: a meadow, a red wall, a sunset. The rule then removes the colour of the thing instead of the lamp." }
  - { q: "Why does a colour matrix increase noise?", a: "It subtracts channels from one another, with weights such as 1.62 and −0.48. The wanted parts partly cancel, the noises add up." }
  - { q: "You read a P3 picture and treat the numbers as sRGB. What do you see?", a: "Duller colours. The same number means a stronger colour in P3." }
ten: |
  Put on sunglasses with yellow lenses. For the first minute everything is yellow. Then you forget it, and paper is white again. When you take the glasses off, the world is blue for a moment. Your brain has calculated the yellow away and does not notice at once that it should stop.

  A camera has no brain for that. It must be told: the lamp is yellow, take some of it away. It looks at the picture and guesses. In the evening, with only one lamp, it often guesses well. On a green meadow it sometimes thinks that the light is green, and then the grass turns grey.
try: "Photograph a white sheet of paper by the window, under a lamp, and outside in the shade. Put the three pictures side by side. Is the paper equally white each time?"
src: [buchsbaum, ffcc, srgb-w3c, bt2020, delbracio-tour, liba-night, colorchecker]
---

{% include pics.html l="wb-warm-none~Lamplight, uncorrected|wb-warm-grey~Grey world|wb-warm-white~Brightest is white|wb-warm-true~With the known lamp" %}

The lamp is a warm one, with much red and little blue. The picture on the left is honest, but nobody remembers the evening like that.

## Guess the lamp

What the sensor measures is a product: colour of the light times colour of the thing. One number, two unknowns. It only works with an assumption.

- **Grey world**: on average a scene is grey. So scale red and blue until the averages agree.
- **Brightest is white**: the brightest thing reflects everything, so it shows the colour of the lamp. Clipped pixels must be left out.
- **Learned**: a small net has seen many scenes with a grey card and predicts the lamp from a histogram of colours. Phones have done this for years; for night pictures it is worth a model of its own.

```python
import numpy as np, cam
lamp = np.array([1.45, 1.0, 0.48])
x = np.minimum(cam.demosaic(cam.normalize(cam.expose(cam.scene(), -0.4, noise=False, tint=lamp))), 1)
ok = x.max(2) < 0.9                                             # leave out what is clipped
truth = 1 / (cam.CAST * lamp)
angle = lambda a, b: np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))

for name, light in (("nothing", cam.CAST), ("grey world", x[ok].mean(0)), ("brightest", np.percentile(x[ok], 99.5, axis=0))):
    g = 1 / light; g = g / g[1]
    print(f"{name:11} red x {g[0]:.2f}  blue x {g[2]:.2f}   {angle(g, truth):4.1f} degrees off")
```
```text
nothing     red x 1.92  blue x 1.67   27.5 degrees off
grey world  red x 1.22  blue x 3.64    2.4 degrees off
brightest   red x 1.41  blue x 3.05    4.0 degrees off
```

The angle between the guessed and the true factors is the usual measure in this field; the brightness does not enter. Below about 2 to 3 degrees few people see a difference.

<div class="lab" data-lab="wblab"></div>

{% include pics.html l="wb-cool-none~Shade, uncorrected|wb-cool-grey~Grey world|wb-cool-true~With the known light" %}

<div class="note" markdown="1">
**Two lamps.** By the window it is blue, under the lamp yellow, and one pair of factors cannot do justice to both. Newer cameras estimate a map of factors instead of a single pair. A little of the cast is usually left on purpose, since candlelight should look like candlelight.
</div>

## From sensor colours to screen colours

White balance makes grey grey. The other colours are still wrong, because the filters on the sensor let through other wavelengths than the ones our eyes react to. A 3 × 3 matrix repairs most of it. It is found by photographing a chart with known colours.

<figure class="plate" data-fig="chart"><figcaption><b>The 24 fields of our chart.</b> The frame of each field is the truth, the left half was made without the matrix, the right half with it. The error is a distance in the CIELAB colour space; 1 is just noticeable.</figcaption></figure>

```python
import numpy as np, cam
print(cam.CCM)
print("each row adds up to", cam.CCM.sum(1).round(3), "so grey stays grey")
print("noise of each channel grows by", np.sqrt((cam.CCM ** 2).sum(1)).round(2))
```
```text
[[ 1.62 -0.48 -0.14]
 [-0.24  1.46 -0.22]
 [ 0.01 -0.52  1.51]]
each row adds up to [1. 1. 1.] so grey stays grey
noise of each channel grows by [1.7 1.5 1.6]
```

A matrix cannot be exact. Two materials may look alike to the sensor and different to the eye, or the other way round. This is called **metamerism**, and it is the reason why white LEDs with a poor spectrum give odd skin tones that no camera can put right.

<details class="walk" id="walk-isp" data-walk="media/isp"><summary>From raw to screen: five small steps for one patch</summary></details>

## What a number means

<figure class="plate" data-fig="gamut"><figcaption><b>Three colour spaces in the CIE diagram of 1931.</b> The corners are the red, green and blue lamps of an ideal screen of that standard.</figcaption></figure>

`(255, 0, 0)` is not a colour until someone says which red is meant. Phones record in **Display P3** today, which covers about a quarter more than sRGB. HDR video uses the even larger **Rec. 2020** as a container. The colour profile in the file says which it is. If it gets lost on the way, for example when an array is saved without it, the colours are quietly wrong.

<div class="pitfall" markdown="1">
**Training data and colour.** Most image libraries read the numbers and ignore the profile. A dataset of newer phone pictures in P3 then reaches the net as if it were sRGB, slightly dull, and in use it receives something else. Convert once when loading.
</div>

## For whom is it right?

For decades films and cameras were tuned with test cards showing light skin, and darker skin came out too dark, too grey or without detail. Exposure, white balance and tone curve all have a share in it. Good teams test with people of all skin tones and in all kinds of light, and let the people concerned judge the result. Google has published its work on this since 2021 under the name Real Tone. If you evaluate a camera or a dataset, make this a separate line in your table and not an average.
