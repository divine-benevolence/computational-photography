---
title: Computational Photography
permalink: /
wide: true
bodyclass: is-home no-terms
---
<section class="ho wide enl">
<div class="ho-t">
<h1>A small lens, and a great deal of arithmetic.</h1>
<p>How a phone turns a handful of photons into a photograph. Sensors, colour, bursts, night, zoom, depth, networks on eight bits, and the question of what is still real. Drag the divider.</p>
</div>
<div class="deck" id="enl"><noscript><p>The comparison needs JavaScript. The rest of the guide reads fine without it.</p></noscript></div>
</section>
<div class="go2 wide"><a href="big_picture.html">One photo in sixteen pictures</a><a class="q" href="video.html">Watch the film</a><a class="q" href="table.html">The periodic table of photography</a></div>
{% include index.html %}

## What you can rely on

All the pictures show one still life. It was built in Blender and rendered as pure light, so the truth is known at every point. A simulated sensor photographs it, with photon noise, colour mosaic and 10 bits. Everything after that is done by the algorithms in this guide, and every decibel on these pages was computed and not estimated. The [code](./b_camera.md) makes all of them again in about a minute.

What a simulation cannot show is said where it matters. Statements about phones, chips and standards come from makers, standards bodies and the trade press up to autumn 2026, and are [listed](./sources.md). Figures given by manufacturers are named as such.

## Where to begin

New to it: the [Big Picture](./big_picture.md), then chapters 1 to 6 in order. If you only read one chapter, read [Align and merge](./07_burst.md), because everything in a modern phone rests on it. Coming from machine learning, begin with [Networks in the camera](./15_learned.md) and go back when you wonder where the noise comes from. For anyone who takes pictures as evidence: [chapter 16](./16_generative.md) and [chapter 18](./18_files.md).

The neighbours: [Vision](https://divine-benevolence.github.io/vision/) for what happens to a picture once it is one, [Quantization](https://divine-benevolence.github.io/quantization/) for nets on eight bits, [Hardware](https://divine-benevolence.github.io/hardware/) for the chips that do it, [Security](https://divine-benevolence.github.io/security/) for signatures, [Export](https://divine-benevolence.github.io/export/) for the way onto the phone.
