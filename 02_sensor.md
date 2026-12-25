---
title: The sensor
dek: Photons free electrons, electrons become a voltage, the voltage a number. At each of these steps something is lost or added, and the shape of the loss decides how we should take pictures.
sum:
  - "A pixel is a bucket for electrons. **Full well** is how many it holds, **read noise** what the electronics add, usually one to three electrons."
  - "Total noise is `√(signal + read noise²)`. In bright areas the light dominates, in deep shadows the electronics."
  - "**Dynamic range** is full well divided by read noise, in stops. **ISO** only sets the amplification before the number is formed."
  - "Many small pixels added up are nearly as good as a few large ones, as long as read noise is small. The area counts."
  - "New in phones: a second capacitor per pixel (**LOFIC**), which measures about 17 stops in one exposure."
near:
  - { u: "hardware/11_fixed_point", t: "Hardware: Fixed point", w: "What a 10-bit converter does to a value." }
  - { u: "quantization/03_the_quantization_formula", t: "Quantization: the formula", w: "Black level and gain are a zero point and a scale." }
quiz:
  - { q: "A pixel holds 6,000 electrons and has a read noise of 2.4. How many stops of dynamic range is that?", a: "log₂(6000 / 2.4) ≈ 11.3 stops." }
  - { q: "Why take one long exposure instead of eight short ones when it is very dark and nothing moves?", a: "Read noise is paid once per readout. With few electrons per frame it weighs heavily, and eight frames pay it eight times." }
  - { q: "What is the black level for?", a: "Noise can also be negative. If zero light were stored as 0, everything below would be cut off, and averaging many dark frames would give a value that is too bright." }
ten: |
  Under each cup in the rain stands a person who measures the water and calls out a number. The person is good, but not perfect: sometimes they say one drop too many, sometimes one too few. If the cup is full, that does not matter. If there are only two drops in it, it matters a lot.

  And if it rains too hard, the cup runs over. Then the person only calls “full!”, and nobody will ever know how much it really was. New sensors have a bowl under each cup that catches what runs over.
try: "Measure one spoonful of water with a large measuring jug, five times. How different are the results? Then do the same with a full jug. When is the error larger, compared with the amount?"
src: [emva, levoy, lofic-petapixel, lofic-gsm, delbracio-tour, hasinoff-hdrplus]
---

<figure class="plate" data-fig="pixel"><figcaption><b>Three pixels in cross-section.</b> Light passes a small lens and a colour filter and frees electrons in the silicon. They collect until they are read out.</figcaption></figure>

At the end of the exposure the charge is turned into a voltage, amplified, and turned into a number by a converter. Phone sensors usually deliver 10 bits, some 12 or 14. The whole path is short enough for a few lines of code, and this guide does all its experiments with it:

```python
import numpy as np, cam
light = np.full((200, 200, 3), 0.18)                # a grey card: 18% of white
for iso, ev in ((100, 0), (400, -2), (1600, -4), (6400, -6)):
    raw = cam.expose(light, ev, iso)                # each time with a quarter of the light, amplified four times as much
    green = raw[0::2, 1::2].astype(float) - cam.BLACK
    print(f"ISO {iso:5}  mean {green.mean():6.1f}  noise {green.std():5.1f}  signal/noise {green.mean() / green.std():5.1f}")
```
```text
ISO   100  mean  138.1  noise   4.7  signal/noise  29.2
ISO   400  mean  138.1  noise   9.6  signal/noise  14.3
ISO  1600  mean  138.1  noise  20.0  signal/noise   6.9
ISO  6400  mean  138.4  noise  45.2  signal/noise   3.1
```

The numbers in the file stay the same; the noise in them doubles from line to line. That is what ISO means: with less light, the amplifier is turned up so that the picture is equally bright.

{% include cmp.html a="iso-100" b="iso-6400" ta="ISO 100" tb="ISO 6400" c="The same scene with one sixty-fourth of the light. Move the divider." %}

## Two noises

<figure class="plate" data-fig="ptc"><figcaption><b>Noise against signal, for one pixel of our simulated sensor.</b> On the left the curve is flat: the electronics decide. On the right it climbs with the root: light decides. Real sensors are measured in exactly this way, and the method is called the photon transfer curve.</figcaption></figure>

Independent noises add as squares: `total = √(signal + read²)`. With a read noise of 2.4 electrons, both parts are equal at 5.8 electrons. Above that, almost nothing would be gained by better electronics.

<div class="lab" data-lab="iso"></div>

This curve decides on tactics. Where light dominates, you may split an exposure into many short ones without losing anything, and that is why [bursts](./07_burst.md) work. In extreme darkness, the read noise is paid once for each frame, and there you want few long ones.

<div class="note" markdown="1">
**The grain of truth in “more sensitive”.** Part of the read noise comes after the amplifier. If you amplify more, that part weighs less. Many sensors also have two sizes of capacitor per pixel (dual conversion gain): the small one gives more volts per electron and therefore less noise, but is soon full. So at higher ISO the read noise in electrons falls a little, and dynamic range falls a lot.
</div>

## When the bucket runs over

A full pixel says nothing about what came later. This is **clipping**, and it is final. Noise, on the other hand, can be averaged away. Hence the first rule of digital exposure: protect the highlights, brighten the shadows afterwards.

<figure class="plate" data-fig="well"><figcaption><b>A second bucket for the overflow.</b> LOFIC stands for lateral overflow integration capacitor.</figcaption></figure>

A sensor with an **overflow capacitor** catches the surplus. Sony announced its first for phones in June 2026, the 50-megapixel LYTIA L910, and claims 100 decibels from a single exposure, about 16.6 stops. OmniVision has supplied such sensors since 2024, for the Honor Magic6 Ultimate among others. The advantage over [several exposures](./08_hdr.md) is that nothing can move between them. These are figures of the manufacturers.

## Are 200 megapixels nonsense?

<div class="lab" data-lab="bin"></div>

Not necessarily. Four small pixels cover the same area as one large one and catch the same light. Added up, they lose only by the read noise, and that has become small. By day you can use the full resolution, for instance to [zoom](./10_superres.md) by cropping. In the evening the sensor combines groups of 4 or 16 before reading out. What does suffer is the speed: more pixels take longer to read.

## What else is in the raw numbers

- **Black level.** Zero light is stored as 64, for example, so that noise can go below. It is subtracted first.
- **Defective pixels.** Some always report too much. They are known or found, and replaced by their neighbours.
- **Shading.** Towards the corners the lens lets less light through, up to two stops in phones. A table corrects it and amplifies the noise there.
- **Rolling shutter.** Rows are read one after the other, usually within 5 to 30 milliseconds. Fast things become slanted.

```python
import numpy as np, cam
dark = np.zeros((400, 400, 3)); raw = cam.expose(dark).astype(float)
print("in the dark:   mean %.2f, noise %.2f" % (raw.mean(), raw.std()))
gain = (cam.WHITE - cam.BLACK) / cam.FULL_WELL
print("one electron is %.3f steps of the converter" % gain)
print("dynamic range  %.1f stops" % np.log2(cam.FULL_WELL / cam.READ))
print("cut at zero:   mean of the noise becomes %.2f instead of 0" % np.clip(raw - cam.BLACK, 0, None).mean())
```
```text
in the dark:   mean 64.00, noise 0.44
one electron is 0.160 steps of the converter
dynamic range  11.3 stops
cut at zero:   mean of the noise becomes 0.10 instead of 0
```

At ISO 100, one electron is only a sixth of a step, so a 10-bit converter rounds away part of the dark detail. Large cameras use 14 bits for that reason, and phones merge several frames, whose rounding errors differ.
