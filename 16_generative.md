---
title: When the camera imagines
dek: A generative model can turn a grey smear into crisp letters. They are letters that could have stood there. Whether they did is something nobody asked the model.
sum:
  - "Restoring means: getting the most likely out of what was **measured**. Imagining means: adding what is **typical**. The transition is gradual."
  - "The less was measured, the more the model decides. From 4 × 4 pixels our program shows a sharp, wrong digit in one of eight cases."
  - "Averages are blurred, samples are sharp. That is why a faithful net looks soft and a beautiful one may lie."
  - "Phones do this today: diffusion zoom, removing people, changing backgrounds. It happens on the device and is marked."
  - "For memories it is a matter of taste. For evidence, medicine and science it is not allowed."
near:
  - { u: "vision/41_generative_vision", t: "Vision: Generative vision", w: "How diffusion models work." }
  - { u: "evals/multimodal_evals", t: "Evals: Multimodal", w: "How to measure whether a model invents things." }
  - { u: "security/", t: "Security", w: "Signatures, and what they prove." }
quiz:
  - { q: "Two nets for zoom: one has a higher PSNR, the other looks better. Is one of them badly trained?", a: "Not necessarily. Beyond a certain point fidelity and perceived quality exclude each other. The first gives the average of all possibilities, the second picks one." }
  - { q: "The craters in a photo of the moon are in the right place. Is it a true photo?", a: "The craters are true, but they do not come from this photo. If the moon had a new crater that night, it would not be in it." }
  - { q: "How do you check a zoom for invention?", a: "Photograph something whose content the model cannot know, such as random letters or a made-up sign, and compare with a picture taken from close up." }
ten: |
  You find an old letter. Rain has washed out a word. “Dear Grandma, I am looking forward to the ____.” You can guess: holidays? cake? cat? All of them fit. If you now write “cake” with a beautiful pen, the letter looks perfect again. But is that what it said?

  A clever phone can fill in washed-out places in photos. It is very good at guessing, and it writes with a beautiful pen. That is why you can no longer see where it guessed. So it ought to add a small note: here I helped.
try: "Cover a part of a photo with your hand and let somebody else draw what is under it. Then take your hand away. What was right, what was invented?"
src: [blau, tensor-g5, pixel10-camera, samsung-moon, ntire-mobile, digits, telea, c2pa-spec, eu-code]
---

<figure class="plate" data-fig="line"><figcaption><b>There is no line between these boxes, only a slope.</b> The colour tells how much of the result comes from the scene.</figcaption></figure>

<div class="lab" data-lab="halluc"></div>

The lab above has no neural net. The program looks through a collection of digits for the one that is most similar when reduced in size, and shows it in full resolution. It always answers sharply, it knows no doubt, and it uses only what it has seen before. A large generative model does the same with much more elegance. The gap stays the same: **the measurement leaves several originals open, and the program chooses one.**

```python
import numpy as np
from sklearn.datasets import load_digits
d = load_digits(); X, y = d.images / 16, d.target; test = np.arange(len(X)) % 5 == 0; rng = np.random.default_rng(0)
for size in (8, 4, 2):
    k = 8 // size; low = np.clip(X.reshape(-1, size, k, size, k).mean((2, 4)) + rng.normal(0, .06, (len(X), size, size)), 0, 1).reshape(len(X), -1)
    dist = ((low[test][:, None] - low[~test][None]) ** 2).sum(2); near = np.argsort(dist, 1)[:, :9]
    best = y[~test][near[:, 0]]; many = [len(set(y[~test][n])) for n in near]
    print(f"{size} x {size} pixels   sharp but wrong: {np.mean(best != y[test]) * 100:4.1f}%   different digits among the nine best: {np.mean(many):.1f}")
```
```text
8 x 8 pixels   sharp but wrong:  2.2%   different digits among the nine best: 1.3
4 x 4 pixels   sharp but wrong: 13.3%   different digits among the nine best: 1.8
2 x 2 pixels   sharp but wrong: 69.2%   different digits among the nine best: 4.3
```

The last column can be used in practice. If the nine best answers do not agree, the model does not know, whatever its picture looks like. For large models you do the same: draw several samples and see what changes between them.

## Average or sample

Suppose a hair could run three pixels to the left or three to the right, with equal probability. The answer with the smallest squared error is the average: two half-transparent hairs, a smear. The answer that looks real is one hair, on the left or the right, and in half of the cases it is wrong, with twice the error.

```python
import numpy as np
left, right = np.zeros(9), np.zeros(9); left[1] = right[7] = 1
mse = lambda a: ((a - left) ** 2).sum() / 2 + ((a - right) ** 2).sum() / 2
print("average of both:   error", mse((left + right) / 2), "  looks like no hair ever did")
print("one of the two:    error", mse(left), "  looks real")
```
```text
average of both:   error 0.5   looks like no hair ever did
one of the two:    error 1.0   looks real
```

Blau and Michaeli proved in 2018 that this holds in general. Fidelity and naturalness form a frontier, and no method can have both beyond it. That is why in competitions there are separate prizes for them. And it is why “looks better” is not an argument that a zoom shows more.

<details class="walk" id="walk-diffusion" data-walk="media/diffusion"><summary>One step of diffusion with guidance</summary></details>

## What phones do

- **Zoom with a diffusion model.** Pixel 10 Pro, from 2025: single-step diffusion, on the device, up to 100×. Faces are treated separately, because invented faces are other people.
- **The moon.** In 2023 a tester photographed a deliberately blurred moon from a screen, and a Galaxy phone gave it craters. Samsung then explained that its scene optimizer recognizes the moon and adds detail with a net.
- **Remove and rearrange.** Whoever takes away a passer-by needs a wall that nobody saw.
- **Choose the best.** Combining faces from several frames of a group. Every part is genuine, the moment never existed.

{% include pics.html l="in-before~A part of the picture|in-hole~One egg is to go|in-after~Filled from the edge inwards, Telea 2004" %}

This old method carries on the colours from the edge. You can see at once that something was repaired. A generative model would put a perfect table there. Which of the two is more honest?

<div class="lab" data-lab="honest"></div>

## Rules that help

1. **Say it.** Marks in the metadata and in the picture ([chapter 18](./18_files.md)). In the EU, providers have had to mark generated and heavily altered pictures in machine-readable form since August 2026; systems already on the market had until 2 December.
2. **Keep the original.** The measured picture belongs beside the improved one.
3. **Know where to stop.** No model for text, number plates or faces of strangers if nothing legible was measured.
4. **Test for invention.** Add pictures to your test set whose truth the model cannot guess.

<div class="pitfall" markdown="1">
**Training on imagined pictures.** If phones invent details, these details end up in datasets, and the next model learns from them how the world looks. Anyone who collects data from phones should therefore read the metadata and, when it matters, ask for raw files.
</div>
