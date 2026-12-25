---
title: What a camera measures
dek: A camera counts photons. Even a perfect camera would deliver noisy pictures in the dark, because light arrives in single portions, and at irregular intervals.
sum:
  - "Light arrives as photons. If a pixel expects `n` of them, the count varies by about `√n`. This is **shot noise**, and no camera can switch it off."
  - "Signal to noise is therefore `√n`. Half the noise costs four times the light."
  - "Three things decide the amount of light: the area of the **opening**, the **time**, and the size of the **sensor**. The sensitivity setting is not one of them."
  - "One **stop** is a factor of two. Everything in photography is counted in stops."
  - "The rest of this guide is about collecting more photons without a larger lens, and about making the best of those you have."
near:
  - { u: "vision/01_image_fundamentals", t: "Vision: Image fundamentals", w: "What a picture is once it is an array." }
  - { u: "math/", t: "Mathematics", w: "Poisson and normal distributions, variance, logarithms." }
quiz:
  - { q: "A pixel receives 400 photons on average. How large is the noise, and what is the signal-to-noise ratio?", a: "About √400 = 20 photons, so the ratio is 400 / 20 = 20." }
  - { q: "You open the lens from f/4 to f/2. How much more light is that?", a: "Four times, two stops. The diameter doubles, and the area grows with its square." }
  - { q: "Why does a phone make noisier pictures in the evening than a large camera with the same f-number and time?", a: "The f-number fixes the light per square millimetre. The large sensor has thirty or more times as many square millimetres, so it collects more photons for the same picture." }
ten: |
  It has just begun to rain. You put ten cups on the table outside, all alike. After a few seconds there are three drops in one cup, five in another, none in a third. Yet the same rain falls everywhere. Only after an hour are all the cups equally full, as far as you can see.

  A camera has millions of such cups, and what falls into them is light. In the dark only a few drops fall, and so neighbouring dots in the picture are differently bright although the wall behind is all of one colour. We call that noise. The cure is easy to say: wait longer, or put out larger cups.
try: "Draw a grid of 5 × 5 squares, drop ten grains of rice on it, and count them in each square. Then do it with a hundred. In which case are the squares more alike?"
src: [levoy, emva, delbracio-tour, szeliski, iphone18-petapixel]
---

{% include pics.html l="photons-1~One photon per white pixel|photons-10~Ten|photons-100~A hundred|photons-1000~A thousand" %}

Nothing is broken in these four pictures. They were computed for a camera without any fault: every photon is counted, and nothing is added. What you see is light itself. The left one is what reaches a phone sensor at night in a hundredth of a second.

<div class="lab" data-lab="rain"></div>

## The law behind the grain

Photons come independently of one another, like drops of rain. If `n` are expected, the actual number spreads around `n` with a standard deviation of `√n`. This is the Poisson distribution, and two lines are enough to see it:

```python
import numpy as np
rng = np.random.default_rng(0)
for n in (4, 100, 2500):
    c = rng.poisson(n, 1_000_000)
    print(f"expected {n:5}   spread {c.std():6.2f}   signal/noise {c.mean() / c.std():5.1f}")
```
```text
expected     4   spread   2.00   signal/noise   2.0
expected   100   spread  10.00   signal/noise  10.0
expected  2500   spread  50.02   signal/noise  50.0
```

A hundred times the light only gives ten times the quality. That explains two things at once: why cameras are so good in sunlight, and why the last bit of improvement in the dark is so expensive.

## Three ways to more light

<figure class="plate" data-fig="stops"><figcaption><b>The f-number is the focal length divided by the diameter.</b> Each step to the right halves the area. The strange numbers are powers of √2.</figcaption></figure>

**The opening.** A smaller f-number means a larger hole. Main cameras of phones have long stood at about f/1.8. The iPhone 18 Pro of September 2026 goes to f/1.48 and can close down to f/4, with six real blades: light when it is dark, depth of field when it is not.

**The time.** Twice as long is twice as much light. The limit is movement, of your hand and of the subject. Without support, a sixtieth to a thirtieth of a second is safe; with optical stabilization it is several times that.

**The area.** The f-number tells you the light per square millimetre. How many square millimetres there are is another matter. A full-frame sensor has about twelve times the area of the largest common phone sensor (see [Numbers worth knowing](./a_numbers.md)). At the same f-number and time, that is twelve times the photons for the same picture.

<figure class="plate" data-fig="lens"><figcaption><b>A lens gathers what one point sends out</b> and brings it together in one point of the sensor. A larger opening gathers more of it.</figcaption></figure>

## How many are there?

The light meter in the phone reports **lux**. From this you can estimate how many electrons a pixel will hold:

```python
def electrons(lux, f, seconds, micron, grey=0.18, qe=0.6):
    on_sensor = lux * grey / (4 * f ** 2)              # lux behind the lens
    photons = on_sensor * seconds * micron ** 2 * 4100 # green light: 4,100 photons per lux second and square micrometre
    return photons * qe                                # the share that frees an electron

for name, lux, t in (("sun", 100_000, 1 / 2000), ("office", 500, 1 / 60), ("living room", 100, 1 / 30), ("street at night", 5, 1 / 15), ("full moon", 0.2, 1 / 4)):
    e = electrons(lux, 1.8, t, 1.2)
    print(f"{name:16} {e:9.1f} electrons   signal/noise {e / (e + 6) ** 0.5:5.1f}")
```
```text
sun                 2460.0 electrons   signal/noise  49.5
office               410.0 electrons   signal/noise  20.1
living room          164.0 electrons   signal/noise  12.6
street at night       16.4 electrons   signal/noise   3.5
full moon              2.5 electrons   signal/noise   0.8
```

In moonlight, with a quarter of a second, a pixel gets hardly any electrons at all. Night mode nevertheless makes a picture out of that. [Chapter 9](./09_night.md) shows how.

<div class="lab" data-lab="expo"></div>

## What computation can and cannot do

A phone cannot have a large lens; it would not fit into a pocket. It has something else: a fast sensor, a gyroscope, and a processor with tens of trillions of operations per second. **Computational photography** is the exchange of glass for arithmetic. There are three kinds of it, and it pays to keep them apart:

1. **Collect more.** Take several pictures and combine them. This truly increases the number of photons (chapters [7](./07_burst.md) to [10](./10_superres.md)).
2. **Use better what is there.** Undo the mosaic, separate noise from detail, reverse a blur (chapters [3](./03_demosaic.md) to [6](./06_tone.md), [13](./13_denoise.md), [14](./14_deblur.md)).
3. **Fill in what is missing** from knowledge about other pictures (chapters [15](./15_learned.md) and [16](./16_generative.md)). This is where photography ends and drawing begins, and there is no fence at the border.

<div class="pitfall" markdown="1">
**“A higher ISO makes the sensor more sensitive.”** It does not. It amplifies what was collected, noise included. A picture at ISO 3200 is noisy because it was made with a thirty-second of the light. [The next chapter](./02_sensor.md) looks at the small part of truth in the saying.
</div>
