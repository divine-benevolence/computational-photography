---
title: Networks in the camera
dek: Where a net replaces a filter, it does so under hard conditions. It has 33 milliseconds, a few watts and eight bits, and its output is not a label but a picture in which every error shows.
sum:
  - "Nets now do the denoising, white balance, segmentation, depth and zoom. The ISP does the regular rest."
  - "Three nets of the same design, 5,836 to 155,916 weights, reach 22.6, 29.4 and 30.7 dB. Non-local means, without training, reaches 29.8."
  - "**Eight bits** cost less than half a decibel. **Four-bit weights**, simply rounded, cost more than five in the larger two."
  - "Cost grows with the number of pixels and the square of the width. So: fold the picture, predict corrections, or work small and enlarge."
  - "Between layers lie hundreds of megabytes. The memory decides, not the multiplications."
near:
  - { u: "quantization/12_qat_foundations", t: "Quantization: QAT", w: "What to do when rounding costs five decibels." }
  - { u: "model-optimization/", t: "Model Optimization", w: "Pruning, distillation, search: how to make a net fit." }
  - { u: "hardware/09_accelerator_anatomy", t: "Hardware: Accelerators", w: "What an NPU is made of." }
  - { u: "export/", t: "Export", w: "From PyTorch to LiteRT, Core AI and QNN." }
quiz:
  - { q: "A net needs 20 ms for Full HD. How long for 12 megapixels?", a: "About six times as long, 120 ms, since the cost is proportional to the number of pixels. Plus overhead for tiles if the memory is no longer enough." }
  - { q: "Why do image nets often predict the difference from the input?", a: "The input is already nearly right. The difference is small and centred on zero, which is easier to learn and easier to quantize." }
  - { q: "Why is per-channel quantization of the weights enough here, but the last layer often stays at 16 bits?", a: "The output is the picture itself. With 8 bits there are 256 steps over the whole range, and in smooth skies you would see bands." }
ten: |
  In the phone lives a very small painter who has looked at millions of pictures: one bad, one good, one bad, one good. By now they have a feeling for how to turn the one into the other.

  But the painter has very little time. In a film, a new picture comes thirty times a second. So they do not look at every dot in peace. They fold the picture up small, paint only the changes on it, and unfold it again. And they use a paint box with 256 colours instead of a million. Usually nobody notices.
try: "Draw a face in ten seconds, then the same one in one minute, then in five. Which strokes do you make first? The painter in the phone also has to know which are the most important."
src: [hdrnet, dncnn, nafnet, restormer, pynet, mai21, ntire-mobile, ntire-esr, unprocessing, pixel11, tensor-g5, pytorch]
---

<figure class="plate" data-fig="net"><figcaption><b>The net of this guide.</b> It was trained for two minutes on a processor with three public photographs and artificial noise. Its output is subtracted from the input.</figcaption></figure>

```python
import torch, numpy as np, cam, tiny
from skimage.restoration import denoise_nl_means
net = tiny.load(); torch.set_num_threads(1)
print("weights", sum(p.numel() for p in net.parameters()), "  file %.0f KB with 32 bits" % (sum(p.numel() for p in net.parameters()) * 4 / 1024))

truth = np.clip(cam.srgb(np.clip(cam.scene(), 0, 1)), 0, 1)[200:640]
noisy = np.clip(truth + np.random.default_rng(0).normal(0, .1, truth.shape), 0, 1)
with torch.no_grad(): out = net(torch.tensor(noisy, dtype=torch.float32).permute(2, 0, 1)[None])[0].permute(1, 2, 0).numpy()
old = denoise_nl_means(noisy, h=.075, sigma=.1, patch_size=5, patch_distance=9, channel_axis=2, fast_mode=True)
for name, y in (("noisy", noisy), ("non-local means", old), ("net", out)): print(f"{name:16} {cam.psnr(np.clip(y, 0, 1), truth):.1f} dB")
```
```text
weights 41676   file 163 KB with 32 bits
noisy            20.5 dB
non-local means  29.8 dB
net              29.4 dB
```

A filter from 2005 is slightly ahead of this small net. That is worth remembering: a net is not better because it is a net. It becomes better with size, training data and the right loss.

<div class="lab" data-lab="netsize"></div>

{% include cmp.html a="dn-noisy" b="dn-net" ta="Noisy" tb="After the net" c="The net had seen a coffee cup, a cat and a rocket in training, and never this scene." %}

## Eight bits

<figure class="plate" data-fig="qnet"><figcaption><b>The net with 41,676 weights, quantized after training.</b> Activations always with 8 bits. No retraining, scales from a single picture.</figcaption></figure>

```python
import torch, tiny
net = tiny.load(); w = net.body[1].weight.detach()                       # one layer: 24 filters
for bits in (8, 6, 4):
    top = 2 ** (bits - 1) - 1
    for name, s in (("per layer  ", w.abs().max() / top), ("per channel", w.abs().amax((1, 2, 3), keepdim=True) / top)):
        e = (w / s).round() * s - w
        print(f"{bits} bits, {name}  signal/error {10 * torch.log10((w ** 2).mean() / (e ** 2).mean()):.1f} dB")
```
```text
8 bits, per layer    signal/error 37.4 dB
8 bits, per channel  signal/error 42.1 dB
6 bits, per layer    signal/error 25.0 dB
6 bits, per channel  signal/error 29.8 dB
4 bits, per layer    signal/error 11.9 dB
4 bits, per channel  signal/error 17.0 dB
```

Six decibels per bit is the old rule for quantizers, and it holds here too. With four bits the error of the weights shows in every pixel. For classification that would be bearable; here the output is the product. The [quantization guide](https://divine-benevolence.github.io/quantization/19_cnn_qat_practice.html) shows how training with rounding wins back most of it.

<details class="walk" id="walk-minmax" data-walk="calib/minmax"><summary>Min–max, per tensor: a conv weight from float32 to int8</summary></details>

<details class="walk" id="walk-intconv" data-walk="calib/intconv"><summary>PTQ end to end: one convolution executed with integers only</summary></details>

## The budget

<div class="lab" data-lab="budget"></div>

At 4K and 30 pictures per second, a net with 10,000 multiplications per pixel needs 2.5 trillion a second. A phone NPU with 40 TOPS can do that on paper several times over. In practice only a third of it is reached, other nets want their share, and after a minute the phone gets warm. So designers save where they can:

- **Fold.** Turn 2 × 2 pixels into one with four times the channels (`pixel_unshuffle`). A quarter of the positions, twice the field of view.
- **Predict small, apply large.** HDRnet computes on 256 × 256 pixels and predicts a grid of affine corrections. The full resolution is only touched by a cheap operation.
- **Replace the expensive parts.** NAFNet does without softmax and GELU, and the winners of the competitions for efficient nets use plain 3 × 3 convolutions with ReLU, because that is what an NPU does fastest.
- **Reuse.** In video most of the picture was already there a moment ago.

<figure class="plate" data-fig="blocks"><figcaption><b>The path through the chip.</b> Every trip to the shared memory costs energy. Newer chips lead the data from the ISP to the NPU directly.</figcaption></figure>

## Whole pipelines

Can one net replace the whole pipeline? *PyNET* and its successors have shown it since 2020: raw in, finished picture out, trained with pairs from a phone and a large camera. PyNET-V2 Mobile needed under 1.5 seconds on a phone for 12 megapixels, and about half a second with an NPU. In products, a mixed form has prevailed. The physics that is known (exposure, noise, alignment, matrix) stays formula, and nets take over the decisions: what is noise, where is the person, what colour is the light. That is easier to test, and when something goes wrong, you know where to look.

<div class="note" markdown="1">
**Training data from the simulator.** For our net three photos were enough because the noise was exactly known. For a real camera one needs its noise model. *Unprocessing* turns finished pictures back into raw data, adds noise there and sends both through the pipeline. In 2018 and 2019 this beat nets trained on real pairs.
</div>

<div class="pitfall" markdown="1">
**Tiles have edges.** If a picture is computed in tiles, each tile needs an overlap as wide as the net can see. Our net sees 19 folded pixels, which is 38 real ones: so at least 18 on each side. If this is forgotten, faint lines appear in the sky, always at the same places.
</div>
