---
title: Depth and portrait blur
dek: A large lens melts the background away. A phone lens is too small for that. But if the phone knows for each pixel how far away it is, it can compute the large lens afterwards.
sum:
  - "The size of the blur disc grows with the square of the focal length. That is why phones show nearly everything in focus."
  - "**Depth** comes from two views (stereo, dual pixels), from a laser, or from a net that has learned what scenes look like."
  - "Stereo fails on blank walls and at edges. On our scene only 36% of the pixels give a reliable match, and of these 87% are right."
  - "The blur must be computed in **linear light** and with a disc, otherwise bright lights become grey smears."
  - "The hard part is hair, glass, and everything that lies between sharp and blurred."
near:
  - { u: "vision/09_depth_estimation", t: "Vision: Depth estimation", w: "The nets that see depth in a single picture." }
  - { u: "vision/12_3d_vision", t: "Vision: 3D vision", w: "Epipolar geometry, point clouds, splats." }
  - { u: "vision/04_semantic_segmentation", t: "Vision: Segmentation", w: "The person mask that saves the outline." }
quiz:
  - { q: "The baseline is doubled. How does the depth error change?", a: "It is halved. The shift between the two pictures doubles, and the uncertainty in pixels stays the same." }
  - { q: "Why does stereo find nothing on a white wall?", a: "Every spot looks like every other. The cost is equally low for all shifts, and the smallest value is chosen by the noise." }
  - { q: "How do you recognize portrait mode in a photo?", a: "By hair with a hard outline, by things at the same distance as the face that are blurred all the same, and by lights that turn into grey patches instead of bright discs." }
ten: |
  Hold up a finger and close first one eye, then the other. The finger jumps. Now look at a tree outside: it hardly jumps at all. What jumps a lot is near, what jumps a little is far. That is how your brain measures how far away things are, without a tape measure.

  A phone with two cameras has two eyes, only very close together. It measures the jump for each dot. Then it knows: this is the face, that is the garden. And now it can paint the garden soft, as if it had one of those big, heavy lenses.
try: "Close one eye and try to touch the tips of two pencils together with your arms outstretched. Then with both eyes open. How often do you miss?"
src: [wadhwa-portrait, garg-dp, sgm, depth-anything, depth-pro, szeliski, pixel11, iphone18-petapixel]
---

<div class="lab" data-lab="focus"></div>

## Why phones cannot do it by themselves

<figure class="plate" data-fig="coc"><figcaption><b>A point that is not in focus becomes a disc.</b> The wider the opening, the larger the disc.</figcaption></figure>

The diameter of the disc on the sensor is, to a good approximation, `f² / N · |1/z_focus − 1/z|`: focal length squared, divided by the f-number, times the difference of the inverse distances. A phone lens has 7 mm focal length instead of 50 for the same field of view. The sensor is smaller too, but that makes up for only one of the two factors.

<div class="lab" data-lab="bokeh"></div>

The iPhone 18 Pro with f/1.48 blurs a little on its own, and close up it is too much at times. That is one reason why its aperture can close.

## Depth from two views

<figure class="plate" data-fig="stereo"><figcaption><b>The nearer a point, the more it moves</b> between the two pictures. The shift is called disparity.</figcaption></figure>

For each small patch in the left picture we look along the same row in the right one for the patch that resembles it most:

```python
import numpy as np, cam
from scipy import ndimage as nd
grey = lambda v: cam.srgb(cam.scene(v) @ [.2126, .7152, .0722])
left, right, z = grey("main"), grey("right"), cam.depth()
f, base = 30 / 36 * 960, 0.065                                    # focal length in pixels, distance of the eyes in metres
cost = []
for d in range(8, 72):                                            # try all shifts
    s = np.zeros_like(right); s[:, d:] = right[:, :-d]
    cost.append(nd.uniform_filter(np.minimum(np.abs(left - s), .12), 9))
cost = np.array(cost); depth = f * base / nd.median_filter(cost.argmin(0) + 8.0, 9)
good = np.abs(depth / z - 1) < 0.08; clear = np.sort(cost, 0)[4] - cost.min(0) > .0035

print("right to within 8%%:   %.0f%% of all pixels" % (good[:, 80:].mean() * 100))
print("clearly best match:   %.0f%% of the pixels, of these %.0f%% right" % (clear[:, 80:].mean() * 100, good[:, 80:][clear[:, 80:]].mean() * 100))
for name, y, x in (("wall", 200, 500), ("chart", 330, 720), ("table", 560, 480)): print(f"{name:7} true {z[y, x]:.2f} m   found {depth[y, x]:.2f} m")
```
```text
right to within 8%:   54% of all pixels
clearly best match:   36% of the pixels, of these 87% right
wall    true 2.92 m   found 3.06 m
chart   true 2.04 m   found 2.08 m
table   true 1.30 m   found 1.24 m
```

{% include pics.html l="depth-true~True distance, from the renderer. Bright is near.|depth-stereo~Found by stereo. Red: no clear match." %}

The wall is a failure, and that is not the fault of the code. A blank surface contains no information about its shift. Better methods add the assumption that neighbours usually have the same depth (**semi-global matching**), or they learn it. The step from “no idea” to “probably like its surroundings” is a guess in either case.

<div class="lab" data-lab="tri"></div>

<details class="walk" id="walk-stereo" data-walk="vision/stereo"><summary>Depth from two cameras: find the shift, then divide</summary></details>

## Other sources

- **Dual pixels.** For autofocus each pixel is divided into two halves, which look through the left and the right half of the lens. That is stereo with one millimetre of baseline. It is just enough for portraits, and no second camera is needed.
- **Laser** (LiDAR, time of flight). Coarse, but reliable on blank walls and in the dark.
- **A single picture and a net.** *Depth Anything* and Apple's *Depth Pro* know from millions of examples how large a chair is and that streets run to the horizon. Outlines are excellent, absolute distances are estimates. A photograph of a photograph fools them.

Phones combine them: the net for form and outline, the measurement for the true scale.

## The computed lens

From picture and depth the blur follows. For each pixel you know how large its disc is. Then you paint from back to front, each layer over the one before.

Two mistakes are widespread. First, blurring the finished picture instead of the linear light. A lamp is a hundred times brighter than the wall. In the finished picture both are nearly white, and the lamp turns into a grey patch:

```python
import numpy as np, cam
wall, lamp, share = 0.3, 60.0, 0.02                               # the lamp covers 2% of the blur disc
right = cam.srgb(np.array(wall * (1 - share) + lamp * share))     # average the light, then encode
wrong = cam.srgb(np.array(wall)) * (1 - share) + 1.0 * share      # encode first, then average
print("in linear light: %.2f   in the finished picture: %.2f   (1 is white)" % (right, wrong))
```
```text
in linear light: 1.00   in the finished picture: 0.59   (1 is white)
```

Second, a Gaussian filter instead of a disc. A real lens shows the shape of its opening; a disc with a sharp edge is what makes the effect believable.

<div class="pitfall" markdown="1">
**The person's outline.** Errors in depth are noticed at once at hair and glasses. That is why a **segmentation mask** of the person is computed as well, and where mask and depth disagree, the mask wins for people. For everything else, a pot plant or a bicycle, the depth has to do it alone, and that is why portrait mode is best at portraits.
</div>

With a depth map in the file, the focus can be moved after the shot. In video, this happens thirty times per second, and the depth must not flicker. The Pixel 11 has a unit of its own in the ISP for it.
