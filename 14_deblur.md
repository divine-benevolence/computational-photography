---
title: Sharpening and deblurring
dek: A blur is a multiplication in the frequency domain, so you can divide by it. In theory. In practice you divide by nearly zero in places, and the noise explodes.
sum:
  - "**Sharpening** enlarges the difference between a picture and its blurred copy. It adds no information."
  - "**Deconvolution** reverses a known blur by dividing in the frequency domain."
  - "Frequencies the blur has erased cannot be brought back. The **Wiener** filter leaves them alone, depending on how much noise there is."
  - "With little noise: blurred 22.0 dB, plain division 21.3, Wiener 30.3. With twenty times the noise the plain division falls to 7.3."
  - "If the movement is not known, it has to be estimated along with the picture. Better: record it with the gyroscope, or do not blur at all."
near:
  - { u: "math/", t: "Mathematics", w: "Fourier transform, convolution, ill-conditioned problems." }
  - { u: "machine-learning/", t: "Machine Learning", w: "The Wiener filter is ridge regression, one frequency at a time." }
quiz:
  - { q: "Where does the ringing beside edges come from?", a: "From the missing frequencies. An edge needs all of them. If some are absent or wrong, waves of just these frequencies remain beside the edge." }
  - { q: "Why does the Wiener filter need to know the noise?", a: "It weighs signal against noise for each frequency. With little noise it may divide by small numbers, with much noise it must leave them alone." }
  - { q: "Phone photos from 2015 often have white seams along dark roofs. What is it?", a: "Halos from too much sharpening with a large radius." }
ten: |
  You have painted a picture with wet paint, and somebody wipes across it with a sponge, from left to right. If you know exactly how they wiped, you can work out where the paint was before, and push it back.

  Thick strokes can be saved. The finest dots are gone; the sponge has mixed them. If you try to bring them back all the same, you are painting them from imagination. And every little speck of dust on the wet paint gets smeared into a long stripe when you push back.
try: "Write your name with a water-based pen and draw a wet finger across it once. Can you still read it? Which strokes have vanished completely?"
src: [wiener-szeliski, richardson, fergus, szeliski, levoy, nafnet]
---

{% include cmp.html a="db-low-blur" b="db-low-wiener" ta="Shaken" tb="Computed back" c="The camera moved along a curve about 15 pixels long. Curve and noise are known here." %}

## Sharpening is not deblurring

**Unsharp masking** comes from the darkroom: picture plus a share of (picture minus blurred copy). It makes edges steeper and so appears sharper, but it does not know anything about the blur. Used lightly, it makes up for the loss of the optics and of demosaicing. Too much of it gives halos.

<div class="lab" data-lab="usm"></div>

## Divide it out

A shake smears each point along the same path. Mathematically this is a convolution with that path, the **kernel**. In the Fourier domain it becomes a multiplication for each frequency, so the inverse is a division.

<figure class="plate" data-fig="spectrum"><figcaption><b>A blur over 9 pixels, and two ways back.</b> At certain frequencies the blur is zero (blue). The plain inverse shoots up there without limit (red). Wiener (teal) stays calm.</figcaption></figure>

```python
import numpy as np, cam
L = np.clip(cam.scene(), 0, 1.2)[:, :959, 1]; H, W = L.shape; rng = np.random.default_rng(0)
k = np.zeros((H, W)); k[0, :9] = 1 / 9                                       # the camera moved 9 pixels to the side
F = np.fft.fft2(k); filt = lambda a, G: np.fft.ifft2(np.fft.fft2(a) * G).real
score = lambda y: cam.psnr(cam.srgb(np.clip(y, 0, 1)), cam.srgb(np.clip(L, 0, 1)))
print("weakest frequency: %.5f of its strength is left" % abs(F).min())
for noise in (0, 0.0005, 0.01):
    b = filt(L, F) + rng.normal(0, 1, L.shape) * noise
    wiener = np.conj(F) / (abs(F) ** 2 + 3 * (noise / 0.12) ** 2 + 1e-9)     # noise against signal
    print(f"noise {noise:6.4f}   blurred {score(b):4.1f}   divided {score(filt(b, 1 / F)):5.1f}   Wiener {score(filt(b, wiener)):5.1f} dB")
```
```text
weakest frequency: 0.00057 of its strength is left
noise 0.0000   blurred 23.9   divided 100.0   Wiener  98.8 dB
noise 0.0005   blurred 23.9   divided  20.0   Wiener  33.1 dB
noise 0.0100   blurred 23.5   divided   6.8   Wiener  25.1 dB
```

Without noise, division is perfect. The slightest noise ruins it. This is the pattern of an **ill-posed problem**: the way there is smooth, the way back is unstable, and one needs additional knowledge. For Wiener this is a single number, the ratio of noise to signal. The formula is the same as in ridge regression.

<div class="lab" data-lab="wien"></div>

{% include pics.html l="db-high-blur~With more noise: blurred, 21.8 dB|db-high-inverse~Divided, 7.3|db-high-wiener~Wiener, 24.1|db-high-rl~Richardson–Lucy, 30 rounds, 26.3" %}

**Richardson–Lucy** goes another way. It begins with a grey picture, computes what the blurred version of it would look like, compares, and corrects by multiplying. Values never become negative, and one stops before the noise is reproduced. Astronomers used it to save the pictures of the Hubble telescope before its mirror was corrected.

<details class="walk" id="walk-deblur" data-walk="media/deblur"><summary>Deblurring: divide the blur out, carefully</summary></details>

## When the path is unknown

Then picture and kernel must be found together. There are countless solutions, the simplest being “the picture was like that and nothing moved”. Fergus and others showed in 2006 how to get out of it: natural pictures have few strong and many weak edges, and among all the solutions one looks for the one with this property. Today nets do it directly, such as **NAFNet**. They are good at ordinary shakes and guess at the rest.

{% include shot.html i="db-kernel" c="<b>The path of the camera in our example,</b> enlarged twelve times. A phone could record it with the gyroscope." %}

## Better not to blur

- **Many short frames** ([chapter 7](./07_burst.md)). They turn blur into noise, and noise can be averaged away. This is the main reason why deblurring has become rare in phones.
- **Stabilization**: the lens or the sensor moves against the hand.
- **Long and short together**: a short frame shows the edges sharply, a long one the colours cleanly. *Photo Unblur* and similar functions fuse the two, faces first.
- **Depth of field** cannot be brought back in this way, since each distance has a kernel of its own. Then one needs the [depth map](./11_depth.md).

<div class="pitfall" markdown="1">
**Work in linear light.** The movement added up light, not gamma-encoded values. Deconvolving a finished JPEG gives rings around every lamp, and the JPEG blocks are sharpened as well.
</div>
