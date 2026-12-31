---
title: Panoramas
dek: Find the same corners in two pictures, compute the bending of the plane from four of them, and lay one picture over the other. The method is twenty years old and is in every phone.
sum:
  - "Two pictures of the same plane, or taken by a camera that only **turns**, are related by a **homography**: a 3 × 3 matrix, 8 unknowns, 4 pairs of points."
  - "Distinctive corners are found and described so that they can be recognized again."
  - "**RANSAC** finds the right ones among the wrong matches by letting small random samples propose a solution. On our scene 142 of 162 matches agree."
  - "Then exposure is equalized and the seam hidden."
  - "If the camera moves sideways, near and far things shift differently, and no single matrix fits."
near:
  - { u: "vision/12_3d_vision", t: "Vision: 3D vision", w: "What to do when the camera moves and does not only turn." }
  - { u: "math/", t: "Mathematics", w: "Homogeneous coordinates and least squares." }
quiz:
  - { q: "Why are four pairs of points enough for a homography?", a: "The matrix has 9 entries, but the overall scale does not matter, which leaves 8. Each pair gives two equations, one for x and one for y." }
  - { q: "Why not fit the matrix to all matches with least squares?", a: "A single wrong match may be hundreds of pixels off and pulls the solution towards itself. Squares give the greatest weight to the worst errors." }
  - { q: "A panorama shows a broken fence in the foreground, though the mountains are perfect. What happened?", a: "The camera was not only turned but also moved. Near things have shifted by a different amount: parallax." }
ten: |
  You have two photos of your room, and on both you can see the same lamp and the same picture on the wall. You lay one over the other so that the lamps match. Then you turn it until the pictures match too. Now the two photos fit together, and you have a wide one.

  The phone does the same, only it does not know what a lamp is. It looks for corners: places where something changes in every direction. It remembers what each corner looks like and searches for it in the other photo. Sometimes it is mistaken. Therefore it asks all the corners how the photo should be shifted, and listens to what most of them say.
try: "Take two photos of a shelf, slightly turned. Print them or draw them, and glue them together. Then take two for which you step to the side. Do they still fit?"
src: [brown-lowe, sift, ransac, lightglue, opencv, szeliski, levoy]
---

{% include pics.html l="pano-0~Turned to the left|pano-1~Middle|pano-2~Turned to the right" %}

{% include shot.html i="pano" c="<b>Put together.</b> The curved outline is what remains when three flat pictures are laid on the plane of the middle one." %}

<figure class="plate" data-fig="planes"><figcaption><b>Each photo is a window with a plane of its own.</b> A homography carries the points from one plane onto another.</figcaption></figure>

## Find corners

A blank patch looks the same if you move it. An edge looks the same if you move along it. Only a **corner** changes with every movement and can be found again exactly. SIFT, the classical method from 2004, finds such places at all sizes and describes each one by 128 numbers: histograms of the gradient directions in its neighbourhood. These numbers hardly change if the picture is turned, enlarged or brightened.

{% include shot.html i="pano-match" c="<b>Matches between two of the pictures.</b> Green ones fit the solution found, red ones do not. The red ones look just as convincing one by one." %}

Learned methods such as SuperPoint and LightGlue are better in difficult light and with large changes of angle. For a panorama taken in one sweep, the classical method is enough.

## Four points and a matrix

In **homogeneous coordinates** a point is `(x, y, 1)`. The matrix is applied, and the result divided by its third component. This division makes parallel lines meet, as in every photograph.

```python
import numpy as np
def homography(a, b):
    """a, b: four or more pairs of points"""
    A = []
    for (x, y), (u, v) in zip(a, b): A += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    return np.linalg.svd(np.array(A, float))[2][-1].reshape(3, 3)        # the vector that A maps closest to zero
def apply(H, p): q = np.c_[p, np.ones(len(p))] @ H.T; return q[:, :2] / q[:, 2:]

yaw = np.radians(18); f = 800; K = np.array([[f, 0, 480], [0, f, 320], [0, 0, 1.0]])
R = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
true = K @ R @ np.linalg.inv(K)                                           # a camera that turns by 18 degrees
rng = np.random.default_rng(0); p = rng.uniform([0, 0], [960, 640], (60, 2)); q = apply(true, p) + rng.normal(0, 0.4, p.shape)
q[:24] = rng.uniform([0, 0], [960, 640], (24, 2))                         # 40% of the matches are nonsense

err = lambda H: np.linalg.norm(apply(H, p[24:]) - apply(true, p[24:]), axis=1).mean()
best = max((homography(p[i], q[i]) for i in (rng.choice(60, 4, replace=False) for _ in range(200))), key=lambda H: (np.linalg.norm(apply(H, p) - q, axis=1) < 3).sum())
ok = np.linalg.norm(apply(best, p) - q, axis=1) < 3
print("all 60 matches:    error %6.1f pixels" % err(homography(p, q)))
print("RANSAC:            error %6.1f pixels, %d matches agree" % (err(best), ok.sum()))
print("and refined:       error %6.1f pixels" % err(homography(p[ok], q[ok])))
```
```text
all 60 matches:    error  428.9 pixels
RANSAC:            error    0.8 pixels, 36 matches agree
and refined:       error    0.1 pixels
```

**RANSAC** (1981) turns the usual procedure around. Instead of fitting to everything and removing errors, it takes the smallest possible sample, computes a solution and counts how many others agree. After enough attempts, one sample was clean.

<div class="lab" data-lab="ransac"></div>

<details class="walk" id="walk-homography" data-walk="media/homography"><summary>Homography: four points decide how two photos fit</summary></details>

## Hide the seam

{% include cmp.html a="pano-hard" b="pano" ta="Laid over each other" tb="Equalized and blended" c="The three pictures were taken with different exposure, as an automatic camera does. On the left you can see the seams." %}

In the overlap both pictures show the same thing, so their ratio is the ratio of the exposures. After this correction the pictures are faded into each other. For fine structures it is better to look for a seam along which both pictures agree, and to blend only the coarse part broadly. That is the same pyramid as in [exposure fusion](./08_hdr.md).

## Where it ends

- **Parallax.** The model presumes that the camera turns about its own centre. An arm's length of movement is harmless for mountains and disastrous for a table.
- **Movement.** People appear twice or are cut in half. The seam is led around them.
- **Large angles.** On a flat plane the edges are stretched further and further, and at 180° it is impossible. Then you project onto a cylinder or a sphere.

The same technique is in many other places: aligning a burst when the hand turns, stabilizing video, scanning documents, and pasting an advertisement onto the edge of a football pitch.

<div class="pitfall" markdown="1">
**Everything on one plane.** If all the matches lie on one wall, the wall is aligned perfectly and nothing else. RANSAC then reports many agreeing matches, and the count alone tells you nothing about the rest of the picture.
</div>
