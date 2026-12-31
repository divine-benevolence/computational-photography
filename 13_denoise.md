---
title: Denoising
dek: All denoising is averaging. The methods differ only in which pixels they consider to belong together.
sum:
  - "Averaging neighbours removes noise and detail alike. Good methods average only what is **alike**."
  - "**Bilateral**: near and of similar colour. **Non-local means**: from anywhere, if the surroundings look alike. **Wavelets**: keep the large coefficients, drop the small ones."
  - "On our scene, with noise of 10%: noisy 20.5 dB, Gaussian 27.3, wavelets 28.4, non-local means 29.8."
  - "A net learns the rule from examples. Usually it is trained to predict the **noise**, not the picture."
  - "The best result by numbers looks smooth. A little fine grain is often preferable."
near:
  - { u: "vision/24_vision_transformers", t: "Vision: Transformers", w: "Attention is non-local means with learned similarity." }
  - { u: "vision/41_generative_vision", t: "Vision: Generative vision", w: "Diffusion models are denoisers, used many times over." }
  - { u: "quantization/20_detection_and_dense_prediction", t: "Quantization: Dense prediction", w: "Why nets that output pictures are sensitive to rounding." }
quiz:
  - { q: "How does the bilateral filter keep an edge sharp?", a: "On the other side of the edge the colours differ, so those pixels get almost no weight, even though they are near." }
  - { q: "What do non-local means and self-attention have in common?", a: "Both compute a weighted average over many positions, with weights from the similarity of the contents and not from distance. In attention the measure of similarity is learned." }
  - { q: "A net trained for noise of 10% is used on a picture with 2%. What happens?", a: "It removes texture that it takes for noise. Give it the noise level as an input, or train over a range of levels." }
ten: |
  Your class is asked how tall the school tower is. Each child guesses. If you take the average, you are usually quite close, because some guess too high and others too low.

  But you may only average children who are talking about the same tower! If a few of them mean the little garden shed, the average is nonsense. When cleaning up a picture, the phone does just that. For each dot it looks for other dots that “mean the same thing”, and takes their average.
try: "Let five people estimate how many noodles are in a jar. Compare the average with each single estimate. Who was closer?"
src: [tomasi, buades, ipol-nlm, bm3d, dncnn, noise2noise, restormer, nafnet, ntire-dn, skimage, unprocessing]
---

{% include pics.html l="dn-noisy~Noisy, 20.5 dB|dn-gauss~Gaussian filter, 27.3|dn-bilateral~Bilateral, 24.0|dn-wavelet~Wavelets, 28.4|dn-nlm~Non-local means, 29.8|dn-net~A small net, 29.4" %}

Every picture here comes from the same noisy one. The net is the one from [chapter 15](./15_learned.md), with 41,676 weights. It has never seen a scene like this.

## Whom do you ask?

<figure class="plate" data-fig="who"><figcaption><b>A noisy step in one dimension.</b> The red dot is to be cleaned. The bars show how much each neighbour counts. The Gaussian filter asks across the edge, the other two do not.</figcaption></figure>

```python
import numpy as np
from scipy import ndimage as nd
rng = np.random.default_rng(4); truth = np.repeat([.25, .78], [200, 200]); x = truth + rng.normal(0, .06, 400)
i = np.arange(400); D = np.abs(i[:, None] - i)
near = np.exp(-D ** 2 / 50)
alike = np.exp(-(x[:, None] - x) ** 2 / .06)
P = np.stack([np.roll(x, s) for s in range(-3, 4)], 1)                                  # the surroundings of each value
patch = np.exp(-np.maximum(((P[:, None] - P) ** 2).mean(2) - 2 * .06 ** 2, 0) / .003)

rms = lambda y: np.sqrt(np.mean((y - truth) ** 2)); edge = np.s_[190:210]
for name, w in (("nothing", np.eye(400)), ("Gaussian", near), ("bilateral", near * alike), ("non-local", patch)):
    y = w @ x / w.sum(1); print(f"{name:10} error {rms(y):.4f}   at the edge {np.sqrt(np.mean((y - truth)[edge] ** 2)):.4f}")
```
```text
nothing    error 0.0607   at the edge 0.0650
Gaussian   error 0.0330   at the edge 0.1295
bilateral  error 0.0182   at the edge 0.0186
non-local  error 0.0129   at the edge 0.0332
```

In matrix form the kinship is plain: each method is a table of weights, and the output is `W x`, divided by the row sums. This is also how one computes **attention**, except that there the similarity is learned.

<div class="lab" data-lab="dnlab"></div>

<details class="walk" id="walk-denoise" data-walk="media/denoise"><summary>Denoising: whom do you ask for advice?</summary></details>

## Another way: in a different basis

A photo consists mostly of slow transitions. In a wavelet or cosine basis a few coefficients are large and the rest nearly zero. Noise, on the other hand, spreads evenly over all of them. So you set everything below a threshold to zero and transform back.

**BM3D** (2007) combines both ideas: collect similar patches, stack them, transform the stack, apply the threshold. It was the yardstick for a decade. Nets first beat it clearly in 2016, with **DnCNN**: 17 convolutional layers that predict the noise, since that is easier than predicting the picture.

## Learning without clean pictures

Where do the clean pictures for training come from? There are three answers. Merge a long burst and call it the truth. Compute noise and add it to good pictures. Or, surprisingly, do without: **Noise2Noise** trains with pairs of two noisy pictures of the same scene. The net cannot predict the noise in the second one, and so its best answer is the average, and that is the clean picture.

```python
import numpy as np
rng = np.random.default_rng(0); truth = rng.uniform(0, 1, 50_000)
x, other = truth + rng.normal(0, .3, truth.shape), truth + rng.normal(0, .3, truth.shape)   # two noisy views
A = np.stack([x, np.ones_like(x)], 1)                                                       # a tiny model: a line
print("trained on clean targets", np.linalg.lstsq(A, truth, rcond=None)[0].round(3))
print("trained on noisy targets", np.linalg.lstsq(A, other, rcond=None)[0].round(3))
```
```text
trained on clean targets [0.481 0.26 ]
trained on noisy targets [0.486 0.258]
```

## How good is it by now?

At the NTIRE competition 2026 twenty teams removed Gaussian noise with a strength of 50 out of 255. The first four were within 0.03 decibels of each other, with 29.90 dB at the top. The team in second place built on **Restormer**, a transformer from 2021. For this artificial problem the end seems to have been reached. What remains are real noise, little computing time, and the question of what is missing in a picture when it is “clean”.

<div class="pitfall" markdown="1">
**Plastic skin.** A net trained on squared error gives the mean of all possible originals. Where it is unsure, it smooths: skin, grass, hair, cloth. The number is excellent, the picture looks like wax. Usual remedies: blend back a part of the original, add fine grain, or train with a perceptual loss, which then [invents](./16_generative.md) instead.
</div>
