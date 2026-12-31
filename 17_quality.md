---
title: Measuring quality
dek: Is this picture better than that one? Numbers answer quickly and often wrongly, people slowly and in disagreement. You need both, and you need to know which question each of them answers.
sum:
  - "**PSNR** measures the mean squared error, in decibels. It is honest and blind: it does not know what a picture is."
  - "**SSIM** compares brightness, contrast and structure in small windows. **LPIPS** compares what a neural net sees."
  - "Five pictures with exactly 26 dB look completely different. Their SSIM lies between 0.52 and 0.98."
  - "All these numbers need the truth. In practice there usually is none, and then you have to ask people."
  - "For people: pairs, random order, enough answers. For 60% against 40% you need about 90."
near:
  - { u: "metrics/", t: "Metrics", w: "All the measures, with formulas and traps." }
  - { u: "evals/", t: "Evals", w: "How to build a test that means something." }
  - { u: "vision/38_evaluation_and_benchmarks", t: "Vision: Evaluation", w: "The same question for recognition." }
quiz:
  - { q: "The mean squared error is halved. By how much does PSNR rise?", a: "10 · log₁₀(2) ≈ 3 dB." }
  - { q: "A net wins by 0.4 dB PSNR on a benchmark. Would you use it in a camera?", a: "Not for that reason alone. Look at pictures of skin, foliage and text, measure time and energy, and let people compare at normal size." }
  - { q: "Why must two pictures be aligned before they are measured?", a: "Shifting by a few pixels destroys both PSNR and SSIM, although nobody would see a difference." }
ten: |
  Two children have copied a drawing of a cat. One copied every line, only everything a little too far to the left. The other drew the lines in the right place but forgot the eyes. Who did better?

  If you put the drawings on top of each other and measure how much does not match, the second wins. If you ask people, everyone says: the first one, of course, the other cat has no eyes! Counting is quick, but it does not know what matters about a cat.
try: "Take three photos of the same thing. Ask five people for the best one, without letting them hear each other's answers. Do they agree?"
src: [ssim, lpips, blau, p910, szeliski, ntire-dn]
---

<figure class="plate" data-fig="qsame"><figcaption><b>Five times the same PSNR.</b> Each picture was damaged until exactly 26 decibels were left.</figcaption></figure>

{% include cmp.html a="q-blur" b="q-bright" ta="Blurred: 26 dB" tb="Brighter: 26 dB" c="According to PSNR these two are equally good." %}

## PSNR

`10 · log₁₀(peak² / mean squared error)`. It needs one line and no assumptions, it can be differentiated, and everybody uses it. As a rule: below 25 dB you see the errors at once, at 30 to 35 only when looking closely, above 40 hardly ever. But this only holds within one kind of error.

```python
import numpy as np, cam
from skimage.metrics import structural_similarity as ssim
from scipy import ndimage as nd
t = cam.srgb(np.clip(cam.scene(), 0, 1))[230:550, 300:780]; rng = np.random.default_rng(0)
s = lambda a, b: ssim(a, b, channel_axis=2, data_range=1.0)
for name, y in (("noise", np.clip(t + rng.normal(0, .05, t.shape), 0, 1)), ("blur", nd.gaussian_filter(t, (2, 2, 0))), ("brighter", np.clip(t + .05, 0, 1)), ("one pixel to the side", np.roll(t, 1, 1))):
    print(f"{name:22} PSNR {cam.psnr(y, t):4.1f}   SSIM {s(t, y):.3f}")
```
```text
noise                  PSNR 26.1   SSIM 0.530
blur                   PSNR 28.0   SSIM 0.837
brighter               PSNR 26.2   SSIM 0.980
one pixel to the side  PSNR 28.9   SSIM 0.950
```

<div class="lab" data-lab="metric"></div>

## Closer to the eye

**SSIM** (2004) takes small windows and asks three things: is the mean the same, the spread, the pattern? A brighter picture keeps its pattern and is hardly punished. Noise in a smooth wall changes the pattern completely.

**LPIPS** (2018) sends both pictures through a trained recognition net and compares the activations. This agrees with people much more often than PSNR or SSIM. It can also be fooled, since it is a net: tiny patterns that nobody sees may change it greatly. Newer measures use features of larger models, or ask a vision-language model for an opinion directly.

**Without a reference.** For a finished phone photo there is no truth. Measures such as NIQE or learned scores estimate how “natural” a picture looks. They are useful for finding the bad ones among thousands. To decide between two good variants they are not reliable enough.

<div class="note" markdown="1">
**Measure where the user is.** On a phone, a photo of 4,000 pixels in width is shown with about 1,200. Noise and sharpness at 100% are then invisible, and brightness and colour decide. State at which size and distance people compared.
</div>

<details class="walk" id="walk-psnr" data-walk="media/psnr"><summary>PSNR and SSIM: how good is the copy?</summary></details>

## Ask people, properly

1. **Pairs, not marks.** “Which one do you prefer?” gives more stable answers than “How good, from 1 to 5?”.
2. **At random.** Which picture is on the left, and in which order, is decided by a random number.
3. **Not only the best scenes.** Night, backlight, skin of all tones, foliage, text, pets, movement.
4. **Repeat a few pairs** in secret. Whoever contradicts themselves is guessing.
5. **Enough answers.** Twenty friends prove very little:

<div class="lab" data-lab="votes"></div>

```python
from math import sqrt
def interval(share, n, z=1.96):                                 # Wilson, 95%
    c = (share + z * z / 2 / n) / (1 + z * z / n); w = z / (1 + z * z / n) * sqrt(share * (1 - share) / n + z * z / 4 / n / n); return c - w, c + w
for n in (20, 100, 400): print(f"60% of {n:3} prefer A: between {interval(.6, n)[0]:.0%} and {interval(.6, n)[1]:.0%}")
```
```text
60% of  20 prefer A: between 39% and 78%
60% of 100 prefer A: between 50% and 69%
60% of 400 prefer A: between 55% and 65%
```

## The laboratory

Beside taste there are things that can be measured directly: resolution from a slanted edge (MTF), noise and dynamic range on grey fields, colour error on a [chart](./05_color.md), shutter lag, distortion. They tell you why a picture is worse, and that is what engineers need. Testing houses combine laboratory values with ratings into one number. It is good for headlines. For decisions look at the parts.

<div class="pitfall" markdown="1">
**What you optimize for, you get.** Train for squared error and you get blurred pictures. Train for a perceptual measure and you get invented texture. Train for the taste of testers and you get more contrast and saturation from year to year, because in a quick comparison the brighter picture wins.
</div>
