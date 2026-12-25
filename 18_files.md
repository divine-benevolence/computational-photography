---
title: Files and proof
dek: The finished picture has to fit into a file that everyone can open, with highlights that older screens cannot show, and with a proof of where it comes from.
sum:
  - "**JPEG** turns 8 × 8 blocks into waves and rounds the fine ones coarsely. It is quantization, from 1992."
  - "At equal fidelity our picture takes 58 KB as JPEG, 32 as WebP, 23 as AVIF. The raw file has 750."
  - "A **gain map** stores beside the ordinary picture how much brighter each spot may shine on a better screen. ISO 21496-1 has made it a common standard."
  - "**JPEG XL** is back: Chrome has decoded it since version 155, in October 2026."
  - "**Content Credentials** (C2PA) sign the picture in the camera. They prove origin, not truth."
near:
  - { u: "quantization/03_the_quantization_formula", t: "Quantization: the formula", w: "Scale, round, scale back. JPEG does it with 64 scales." }
  - { u: "security/06_public_keys", t: "Security: Public keys", w: "How a signature works." }
  - { u: "security/14_supply_chain", t: "Security: Supply chain", w: "The same idea, proof of origin, for software." }
quiz:
  - { q: "Why do JPEG blocks become visible at low quality?", a: "Each block of 8 × 8 is rounded by itself. If only the mean is left, neighbours no longer match at the border." }
  - { q: "What does a program show that knows nothing about gain maps?", a: "The ordinary picture. It is stored in the file as a normal JPEG, and the map is simply ignored." }
  - { q: "A picture has no credentials. Is it a fake?", a: "That does not follow. Most cameras do not sign yet, and many services remove the data. Only a valid signature says something." }
ten: |
  You want to describe a picture to a friend over the phone. You could name every single dot, but that takes days. Instead you say: “At the top it is blue, getting lighter towards the bottom. On the left there is a tree.” You leave out the finest things, because your friend will not miss them.

  A picture file does the same. It says for each little square: this bright, getting darker to the right, a few stripes. That is enough for the eye. And at the bottom of the file a good camera puts a seal, like on an old letter: this came from me, and nobody has changed it.
try: "Describe a simple picture to somebody in five sentences and let them draw it. Then in ten sentences. How much better does it get? Was it worth twice the words?"
src: [jpeg, chrome-jxl, avif, iso-gain, ultrahdr, bt2100, c2pa-spec, c2pa-guide, pixel-c2pa, eu-code, dng, pillow]
---

<div class="lab" data-lab="dct"></div>

## How JPEG saves

The picture is split into brightness and two colour components, and the colours are often stored at half resolution. Each block of 8 × 8 values is written as a sum of 64 cosine waves (**DCT**). Then each of the 64 numbers is divided by an entry of a table and rounded. For slow waves the divisor is small, for fast ones large. Most become zero and are packed.

```python
import numpy as np
from scipy.fft import dctn, idctn
x, y = np.meshgrid(np.arange(8), np.arange(8)); block = 90 + 14 * x + 5 * y + 6 * ((x + y) % 2)             # a gradient with a fine pattern
c = dctn(block - 128.0, norm="ortho")
Q = np.fromfunction(lambda u, v: 8 + 7 * (u + v), (8, 8))                                                    # coarser for finer waves
q = np.round(c / Q); back = idctn(q * Q, norm="ortho") + 128
print("numbers left:", int((q != 0).sum()), "of 64    largest error:", int(abs(back - block).max()), "of 255")
print(q.astype(int)[:3])
```
```text
numbers left: 4 of 64    largest error: 6 of 255
[[ 32 -17   0  -1   0   0   0   0]
 [ -6   0   0   0   0   0   0   0]
 [  0   0   0   0   0   0   0   0]]
```

{% include pics.html l="jpg-90~Quality 90: 126 KB|jpg-30~Quality 30: 32 KB|jpg-8~Quality 8: 17 KB" %}

<figure class="plate" data-fig="files"><figcaption><b>The same picture, 960 × 640.</b> The last three were compressed until 38 decibels were reached in brightness. One picture is not a benchmark; the order is typical.</figcaption></figure>

Newer formats predict each block from its neighbours, choose block sizes freely and pack better. **HEIC** comes from the video codec HEVC and has been the standard on iPhones since 2017. **AVIF** comes from AV1 and is free of charge. **JPEG XL** was designed for photos: up to 32 bits per channel, HDR, stepwise loading, and it can repack old JPEGs into smaller files without any loss. Google removed it from Chrome in 2022 and has brought it back in 2026, with a decoder in Rust, since image decoders are a favourite target for [attacks](https://divine-benevolence.github.io/security/03_how_attacks_unfold.html).

## Brighter than white

A good phone screen reaches 2,000 candela per square metre and more, while ordinary white is shown at 200 to 500. So there is room above white: for lamps, reflections, the sky. How do you store that without making the picture ugly on all older screens?

<figure class="plate" data-fig="box"><figcaption><b>One file, two pictures.</b> The map says for each spot by how many stops it may be brighter.</figcaption></figure>

{% include pics.html l="gm-sdr~The ordinary picture|gm-map~The gain map|gm-hdr~Together, darkened here so that you can see the highlights" %}

```python
import numpy as np, cam
L = cam.scene() * 1.1; Y = lambda a: a @ [.2126, .7152, .0722]; e = 1 / 64
sdr = np.clip(cam.tone(cam.scene(), 2.2, 3), 0, 1)
stops = np.log2((Y(L) + e) / (Y(sdr) + e)); top = np.percentile(stops, 99.9)
m = np.round(np.clip(stops / top, 0, 1) * 255).astype(np.uint8)[::4, ::4]                                   # 8 bits, a sixteenth of the pixels

room = 2.0                                                                                                   # this screen can go 2 stops above white
gain = m.repeat(4, 0).repeat(4, 1) / 255 * top * min(1, room / top)
print("map %s, up to %.1f stops" % (m.shape, top))
print("white paper x %.1f    window x %.1f" % (2 ** np.median(gain[400:600, 100:300]), 2 ** gain[60, 60]))
```
```text
map (160, 240), up to 5.4 stops
white paper x 1.1    window x 3.5
```

Google introduced this in 2023 as **Ultra HDR**, Apple calls it Adaptive HDR, and **ISO 21496-1** describes the common form. Android 15 writes both kinds of metadata. The appeal is that the result adapts: on a screen in the sun there is no room left, and one sees the ordinary picture. Video goes another way and stores absolute brightness (PQ) or an extended curve (HLG).

<div class="pitfall" markdown="1">
**A gain map is easily lost.** Cropping, scaling, converting: every program that does not know it drops it without a word. Test your own path, from upload to thumbnail.
</div>

## Where does this picture come from?

<figure class="plate" data-fig="cred"><figcaption><b>A chain of signatures.</b> Each program adds a signed entry. If one tears off the data, a watermark can lead back to it.</figcaption></figure>

**C2PA** is the common standard; the visible name is *Content Credentials*. The camera computes a hash of the picture and signs it together with time and device, with a key in a protected chip. Editing programs add their steps. Since version 2.3 of January 2026 this has covered more formats, and there is a test programme for products. The Pixel 10 (2025) was the first phone that signs every photo, and it holds the second and so far highest level of assurance there. Pictures made with AI are marked as such, and so are pictures without AI, so that the absence of a mark does not mislead anyone.

<div class="lab" data-lab="creds"></div>

Two gaps remain. The data can be removed, by a screenshot for instance. This is why the credentials are combined with an invisible **watermark** in the picture itself, which leads back to the record. And a camera can photograph a screen. The signature is correct then, but the picture shows a picture.

In the EU, Article 50 of the AI Act has applied since August 2026: generated pictures must be marked in machine-readable form. The accompanying code of practice of June 2026 asks for at least two layers, for example metadata and a watermark.
