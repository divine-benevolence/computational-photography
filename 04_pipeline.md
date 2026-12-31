---
title: The pipeline
dek: Between the raw numbers and the picture lie about ten steps. Fixed hardware does them billions of times per second. Which order they come in is not a matter of taste.
sum:
  - "The path: black level, white balance, demosaic, denoise, colour matrix, tone, gamma, sharpen, encode."
  - "The first half works on **linear light**, where double the number means double the light. The second works on values prepared for the eye."
  - "Everything that adds, averages or scales light belongs in the linear half."
  - "An **image signal processor** (ISP) does this in fixed hardware, row by row, without ever storing the whole picture."
  - "**Raw** files stop the pipeline after the first steps and leave the decisions to you."
near:
  - { u: "hardware/22_streaming_interfaces", t: "Hardware: Streaming interfaces", w: "Line buffers and ready/valid: how an ISP is built." }
  - { u: "chips/", t: "Chips", w: "Where ISP, NPU and GPU sit in a phone chip." }
  - { u: "inference/10_edge_and_embedded", t: "Inference: Edge", w: "The same limits, seen from the side of the networks." }
quiz:
  - { q: "Why denoise before sharpening?", a: "Sharpening enlarges differences between neighbours. Noise consists of such differences, so it would be enlarged as well." }
  - { q: "Two exposures are to be averaged. Before or after gamma?", a: "Before. Only there does the average of the numbers correspond to the average of the light." }
  - { q: "Why does an ISP not need memory for a whole picture for a 5 × 5 filter?", a: "It needs only the last five rows at any time. When a new row arrives, the oldest is dropped." }
ten: |
  Pizza is made in steps: dough, sauce, cheese, oven. All the steps are easy. But if you put the cheese on before the sauce, or the sauce after the oven, it is no longer a proper pizza.

  A phone makes a picture in about ten steps, always in the same order. It does this for every single dot, and there are twelve million dots. For that it has a part of its own that can do only this, but at a mad speed, like a pizza maker with a thousand hands.
try: "Write down how you brush your teeth, in at least six steps. Swap two of them. Which swap is harmless, which is nonsense?"
src: [karaimer, delbracio-tour, hasinoff-hdrplus, dng, pixel11]
---

{% include cmp.html a="step-raw" b="step-final" ta="Raw numbers" tb="Finished picture" c="Both sides contain the same measurement. Between them lie the steps of this chapter." %}

<div class="lab" data-lab="steps8"></div>

<figure class="plate" data-fig="pipe"><figcaption><b>A typical order.</b> Every manufacturer varies it. What does not vary is that light is treated as light first and as a picture afterwards.</figcaption></figure>

## The same in code

Take away the comments and the pipeline of this guide has eight lines. It lives in [`code/cam.py`](https://github.com/divine-benevolence/computational-photography/blob/main/code/cam.py).

```python
import numpy as np, cam
raw = cam.expose(cam.scene(), ev=0, iso=100)                   # 640 x 960 numbers from 0 to 1023
x = cam.normalize(raw);            print("one value per pixel ", x.shape, "mean %.3f" % x.mean())
x = cam.demosaic(x);               print("red, green, blue    ", x.shape, x.mean((0, 1)).round(3))
x = np.minimum(cam.white_balance(x), 1); print("white balance       ", x.mean((0, 1)).round(3))
x = cam.color_correct(x);          print("colour matrix       ", x.mean((0, 1)).round(3))
x = cam.srgb(cam.tone(x));         print("tone and gamma      ", x.mean((0, 1)).round(3))
```
```text
one value per pixel  (640, 960) mean 0.254
red, green, blue     (640, 960, 3) [0.217 0.289 0.22 ]
white balance        [0.305 0.288 0.276]
colour matrix        [0.316 0.287 0.27 ]
tone and gamma       [0.592 0.545 0.493]
```

<details class="walk" id="walk-isp" data-walk="media/isp"><summary>From raw to screen: five small steps for one patch</summary></details>

## Two worlds

**In linear light, numbers are quantities.** Two lamps together give the sum. Averaging, scaling, blurring, removing a blur, merging exposures: all of that is only right here. The noise can also be calculated here, as `√(signal + read²)`.

**After gamma, numbers are brightness impressions.** Eyes react to ratios, not to differences. A curve spreads the dark values, so that 8 bits suffice. Sharpening and compression belong here, because they should be even for the eye.

Many mistakes come from mixing the two. A blur computed after gamma turns a bright lamp into a dull smear, and [chapter 11](./11_depth.md) shows it. If you train a net on finished pictures with artificial noise and then use it on raw data, it will fail for the same reason.

## In hardware

<div class="lab" data-lab="rate"></div>

A 4K video with 60 pictures per second is half a billion pixels every second. An **image signal processor** handles this in a fixed chain: a few rows are stored, each clock cycle one or several pixels come in at the front and leave at the back. No instructions are fetched, and nothing goes to main memory in between. That is why it needs a small fraction of the energy of a processor.

<div class="deeper" markdown="1">
**Why the memory decides.** Reading 64 bits from the main memory of a phone costs about as much energy as hundreds of 8-bit multiplications. A step that writes the picture out and reads it back in can therefore be more expensive than the step itself. ISPs keep rows on the chip, and tools such as Halide were invented to write programs in this way: compute a strip through all steps, then the next. [The memory wall](https://divine-benevolence.github.io/chips/11_memory_wall_and_bandwidth.html) explains the numbers.
</div>

The border between ISP and NPU is moving. The Tensor G6 of the Pixel 11 (August 2026) has an ISP with an accelerator of its own for portrait video, so that depth and blur run in 4K while recording. More on this in [chapter 15](./15_learned.md).

## Raw

A raw file such as **DNG** contains the numbers after the black level, the pattern, the noise values, and the camera's suggestions for white balance and colour. The decisions can be taken later. Phone “raw” is often something in between: many frames already merged, but still linear, without tone curve and sharpening. That is a sensible place to cut, because merging needs the camera and the rest needs taste.

<div class="pitfall" markdown="1">
**A raw file from another camera is another world.** Pattern, black level, colour matrix and noise differ. A net that was trained on the raw data of one sensor usually needs new training or a conversion for the next. Always normalize with the values from the file, never with fixed ones.
</div>
