---
title: The whole camera in one file
dek: Everything together, from the photons to the merged picture. You can run it, take it apart, and see what each piece contributes.
sum:
  - "`code/cam.py` simulates a sensor and develops the picture, in about seventy lines of NumPy."
  - "The scene is rendered light, so there is a truth, and every step can be judged with a number."
  - "Merging frames contributes most, then the treatment of colour noise. Everything else is craft."
  - "All pictures of this guide can be made again with one command."
near:
  - { u: "code/", t: "Code", w: "More programs from the other guides, to read and run." }
  - { u: "pytorch-essentials/", t: "PyTorch Essentials", w: "To turn the steps into layers that can be trained." }
quiz:
  - { q: "Why is a rendered scene better for learning than a photo?", a: "A photo has already been through a camera: noisy, clipped, compressed. A renderer delivers the light itself, so that you know what the right answer would have been." }
  - { q: "What is this simulation missing?", a: "Lens errors, light that leaks between pixels, fixed patterns, defective pixels, movement within a frame. Real raw data has all of them." }
ten: |
  When you have learned to bake bread, there comes a day when you no longer look at the recipe. You know why the dough has to rest, and what happens if you forget the salt.

  On this page is the whole recipe for a photo. You can leave out something each time and see what goes wrong. Without white balance it turns green. Without gamma it is dark. Without the many frames it is full of sprinkles. After that you know what each ingredient is for.
try: "Cook something simple from memory and leave out one ingredient on purpose. Can the others at the table guess which?"
src: [hasinoff-hdrplus, malvar, blender, numpy, scipy, delbracio-tour]
---

<div class="lab" data-lab="camera"></div>

## Sixteen frames in the dark

```python
import numpy as np, cam
from scipy import ndimage as nd
scene = cam.scene(); truth = cam.srgb(np.clip(scene, 0, 1)); view = np.s_[250:600, 40:900]
ev, iso, n = -7, 6400, 16                                             # 1/128 of the light

rng = np.random.default_rng(5); hand = np.cumsum(rng.normal(0, 2.5, (n, 2)), 0); hand -= hand[0]
move = lambda a, d: np.stack([nd.shift(a[..., c], d, order=1, mode="nearest") for c in range(3)], 2)
burst = [cam.expose(np.clip(move(scene, d), 0, None), ev, iso, seed=i) for i, d in enumerate(hand)]

def finish(x): return np.clip(cam.srgb(cam.color_correct(np.minimum(x / cam.CAST, 1)) * 2), 0, 1)
def shift_between(a, b):                                              # phase correlation
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])); F = np.fft.fft2((a - a.mean()) * w) * np.conj(np.fft.fft2((b - b.mean()) * w))
    p = np.fft.ifft2(F / (abs(F) + 1e-9)).real; y, x = np.unravel_index(p.argmax(), p.shape)
    return [v - s if v > s / 2 else v for v, s in zip((y, x), p.shape)]
def denoise_colour(x):
    b = np.minimum(x / cam.CAST, 1); g = b[..., 1]
    return np.stack([nd.gaussian_filter(b[..., c] - g, 3) + nd.gaussian_filter(g, .7) for c in range(3)], 2) * cam.CAST

frames = [cam.demosaic(cam.normalize(r)) for r in burst]; guide = [nd.gaussian_filter(f[..., 1], 2) for f in frames]
merged = sum(move(f, shift_between(guide[0], g)) for f, g in zip(frames, guide)) / n
for name, x in (("one frame", frames[0]), ("averaged, not aligned", sum(frames) / n), ("aligned and merged", merged), ("and colour noise removed", denoise_colour(merged))):
    print(f"{name:26} {cam.psnr(finish(x)[view], truth[view]):.1f} dB")
```
```text
one frame                  14.7 dB
averaged, not aligned      20.0 dB
aligned and merged         21.9 dB
and colour noise removed   24.8 dB
```

This is a night mode in thirty lines. It lacks the suspicion of [chapter 7](./07_burst.md), so a moving person would become a ghost.

## The files

| File | What it does |
|---|---|
| [`tools/render_scene.py`](https://github.com/divine-benevolence/computational-photography/blob/main/tools/render_scene.py) | builds the still life in Blender and renders it as linear light, from five positions |
| [`code/cam.py`](https://github.com/divine-benevolence/computational-photography/blob/main/code/cam.py) | sensor, raw numbers, demosaic, colour, tone |
| [`code/tiny.py`](https://github.com/divine-benevolence/computational-photography/blob/main/code/tiny.py) | the denoising net of [chapter 15](./15_learned.md) |
| [`tools/make_images.py`](https://github.com/divine-benevolence/computational-photography/blob/main/tools/make_images.py) | every picture and every number, chapter by chapter |
| [`tools/train_net.py`](https://github.com/divine-benevolence/computational-photography/blob/main/tools/train_net.py) | trains and quantizes the net |

```bash
git clone https://github.com/divine-benevolence/computational-photography
cd computational-photography
pip install numpy scipy scikit-image opencv-python-headless scikit-learn pillow torch
python3 tools/make_images.py            # all chapters, about a minute
```

## With your own pictures

Phones can save raw files: on Android in the expert mode of the camera app, on the iPhone as ProRAW or with an app such as Halide or Indigo. The Python package `rawpy` reads them and gives you exactly the array with which this guide began. Black level, pattern, white balance and matrix are in the file. Everything from [chapter 3](./03_demosaic.md) on works with it.

<figure class="plate" data-fig="pipe"><figcaption><b>The way once more.</b> If you can say of each box what would be missing without it, you have understood the guide.</figcaption></figure>

## Ideas to try

1. Give `cam.py` a lens: a slight blur before the mosaic, darker corners.
2. Replace the demosaic step by a small net. How large must it be before it beats Malvar's filter?
3. Quantize that net to 8 and to 4 bits, and compare with [the recordings in chapter 15](./15_learned.md).
4. Merge with a weight for each frequency instead of each pixel, as HDR+ does.
5. Export the whole pipeline as one graph with [Export](https://divine-benevolence.github.io/export/) and measure it on your phone.
