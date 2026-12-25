---
title: Numbers worth knowing
dek: Stops, f-numbers, pixel sizes, electrons, milliseconds. For estimating in your head and for noticing when something cannot be right.
sum:
  - "One stop is a factor of two. Three decibels of PSNR are a factor of two in squared error. Six decibels are one bit."
  - "Each full f-stop multiplies the number by √2: 1.4, 2, 2.8, 4, 5.6, 8."
  - "The sensor of a good phone has 8% of the area of full frame, that of a simple one less than 3%."
  - "A 12-megapixel photo has 12 MB raw at 8 bits, 15 MB at 10 bits, and 2 to 4 MB as a JPEG."
near:
  - { u: "chips/", t: "Chips", w: "The corresponding numbers for energy and memory." }
  - { u: "metrics/", t: "Metrics", w: "Decibels, percentiles, intervals." }
quiz:
  - { q: "f/2, 1/60 s, ISO 400. You want 1/250 s. Which ISO at the same opening?", a: "Two stops less time (60 → 120 → 250), so two stops more amplification: ISO 1600." }
  - { q: "A sensor claims 14 stops with a 10-bit converter. Can that be?", a: "Not in a single linear readout: 10 bits hold at most 10 stops. It needs two readouts, a kinked curve, or several exposures." }
ten: |
  Some numbers one should carry in one's pocket. A door is about two metres high. A step is less than a metre. With that you can estimate how tall a house is without climbing up.

  Photographers have such numbers too. One step in the time setting is always half or double, and so is one step in the opening. If you know that, you can do sums in your head: twice as dark, one step to the left. That is all.
try: "Estimate how many steps it is from your bed to the kitchen. Then count. If you were wrong, what would have helped you to estimate better?"
src: [levoy, szeliski, iphone18-petapixel, emva]
---

<div class="lab" data-lab="stopcalc"></div>

## Sensors, true to scale

<figure class="plate" data-fig="sensors"><figcaption><b>At the same f-number and time, the photons per picture go with the area.</b> The “inches” in the names are historical and measure nothing on the sensor itself.</figcaption></figure>

## Light

| Scene | Lux | Typical for a phone |
|---|---:|---|
| Sun | 100,000 | 1/4000 s, ISO 50 |
| Overcast | 10,000 | 1/500 s |
| Office | 500 | 1/60 s |
| Living room, evening | 50 to 100 | 1/30 s, several frames |
| Candle, one metre away | 1 | night mode |
| Full moon | 0.2 | night mode, seconds |
| Stars only | 0.001 | tripod, minutes |

From sun to moon are 19 stops. Within one scene there are often 10 to 14, and up to 20 with the lamp in the picture.

## Equalities

| One stop | is |
|---|---|
| Light | × 2 |
| f-number | × 1.41 |
| Time, ISO | × 2 |
| Signal to noise, limited by light | × 1.41 |
| Decibels, as sensor makers count | 6.02 |
| Bits | 1 |

```python
from math import log2, log10
print("100 dB dynamic range  = %.1f stops" % (100 / (20 * log10(2))))
print("8 frames merged       = %.0f stops of light, %.1f times the signal/noise" % (log2(8), 8 ** .5))
print("full frame / 1/1.3 in = %.1f stops" % log2(36 * 24 / (9.8 * 7.3)))
print("f/1.48 against f/1.78 = %.2f stops" % (2 * log2(1.78 / 1.48)))
print("blur spot at f/1.8    = %.1f micrometres (green)" % (2.44 * .55 * 1.8))
print("12 MP, 10 bits, 30/s  = %.0f MB per second" % (12e6 * 10 / 8 * 30 / 1e6))
```
```text
100 dB dynamic range  = 16.6 stops
8 frames merged       = 3 stops of light, 2.8 times the signal/noise
full frame / 1/1.3 in = 3.6 stops
f/1.48 against f/1.78 = 0.53 stops
blur spot at f/1.8    = 2.4 micrometres (green)
12 MP, 10 bits, 30/s  = 450 MB per second
```

## Pixels

| | |
|---|---|
| Pixel size, 200 MP sensor | 0.5 to 0.6 µm |
| after combining 4 × 4 | 2.2 to 2.4 µm |
| Pixel size, full frame 24 MP | 6 µm |
| Full well, per square micrometre | 4,000 to 6,000 electrons |
| Read noise | 1 to 3 electrons |
| Share of photons that count | 50 to 90% |

## Time

| | |
|---|---|
| One picture at 30 or 60 per second | 33 or 17 ms |
| Reading out a sensor, rolling | 5 to 30 ms |
| Hand-held without stabilization | 1/60 to 1/30 s |
| A blink of an eye | 100 to 150 ms |
| What people accept after pressing | under 1 s |

These are round figures for estimating. For a particular device look in its data sheet.
