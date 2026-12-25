---
title: The Big Picture
dek: Somebody presses the button in a dim room. Follow the light from the lamp to the finished file, through everything that happens in the next second.
wide: true
bodyclass: no-terms
scripts: [/assets/js/bigpic.js]
ten: |
  You press the button, and the phone says “click”. That sound is made up; nothing clicks inside it. In truth a small factory starts to work.

  First, buckets catch light. Then somebody counts the drops. Others paint the colours in, because each bucket knew only one. Then eight pictures are laid on top of each other, and what does not fit is thrown out. Somebody makes the window darker and the corner brighter. At the end the picture is folded up small and gets a seal. All of that takes less than a second, and then the factory sleeps until the next click.
try: "Play the factory with your family: one draws the outlines, one paints red, one blue, one green, one signs it. How long do you need for one picture?"
src: [hasinoff-hdrplus, delbracio-tour, liba-night, levoy]
---
<div class="tour wide">
<div class="tour-stage"></div>
<div class="tour-cards">
<section class="stop-card"><h2>Click</h2><p>A table by the window, in the evening. It is bright outside and dark in the room. Your finger touches the button. In one second there will be a picture.</p></section>
<section class="stop-card"><h2>Few photons</h2><p>From the lamp light falls on a lemon, from the lemon into the lens. It comes in single portions, irregularly, like rain. In a dim room there are few of them, and so the picture will be grainy. That is not the fault of the camera.</p><p class="go-to"><a href="01_light.html">What a camera measures</a></p></section>
<section class="stop-card"><h2>A small opening</h2><p>The hole in the phone is four or five millimetres wide. A large camera has a hundred times the area. Everything that follows is there to make up for this difference.</p><p class="go-to"><a href="01_light.html">Three ways to more light</a></p></section>
<section class="stop-card"><h2>Buckets</h2><p>Each pixel collects electrons. If there are too many, it overflows, and the window turns white. If there are too few, the noise of the electronics drowns them.</p><p class="go-to"><a href="02_sensor.html">The sensor</a></p></section>
<section class="stop-card"><h2>One colour each</h2><p>In front of every pixel sits a filter: red, green or blue. Two of three values are missing everywhere. They are computed from the neighbours.</p><p class="go-to"><a href="03_demosaic.html">Colour from a mosaic</a></p></section>
<section class="stop-card"><h2>Eight at once</h2><p>The phone does not take one picture. It has been recording all along and now takes the last eight frames. Each is bad: too dark, on purpose, so that the window survives.</p><p class="go-to"><a href="07_burst.html">Align and merge</a></p></section>
<section class="stop-card"><h2>On top of each other</h2><p>Your hand trembled. Tile by tile, the phone works out by how much each frame has moved, down to parts of a pixel. Then it averages. The noise falls to a third.</p><p class="go-to"><a href="07_burst.html">Aligning</a></p></section>
<section class="stop-card"><h2>With suspicion</h2><p>Something rolled through the picture meanwhile. There the frames disagree, and only one of them counts. Otherwise there would be eight pale balls.</p><p class="go-to"><a href="07_burst.html">Merging with suspicion</a></p></section>
<section class="stop-card"><h2>The trembling helps</h2><p>Because each frame looked at slightly different places, together they know more than any one of them. You can enlarge this picture, and there really is something to see.</p><p class="go-to"><a href="10_superres.html">Zoom and super-resolution</a></p></section>
<section class="stop-card"><h2>White is white</h2><p>In lamplight everything is orange. Your eye subtracts that; the camera has to guess the lamp. Two factors and a small matrix put the colours right.</p><p class="go-to"><a href="05_color.html">White balance and colour</a></p></section>
<section class="stop-card"><h2>The window and the room</h2><p>The light in the scene spans fourteen stops, the screen shows eight. So the window is darkened and the room is lifted, each place by itself, and the edges in between stay clean.</p><p class="go-to"><a href="06_tone.html">Tone</a></p></section>
<section class="stop-card"><h2>A net takes a look</h2><p>What noise is left goes through a small neural net with eight-bit numbers. It has a few milliseconds. It has learned what wood, skin and noise look like.</p><p class="go-to"><a href="15_learned.html">Networks in the camera</a></p></section>
<section class="stop-card"><h2>Near and far</h2><p>From two views, or from experience, the phone knows how far away everything is. With that it can imitate a large lens and let the background melt.</p><p class="go-to"><a href="11_depth.html">Depth and portrait blur</a></p></section>
<section class="stop-card"><h2>Here it gets delicate</h2><p>You zoom in further and further. At some point nothing more was measured. A model can go on drawing all the same, sharp and plausible. It may also be wrong.</p><p class="go-to"><a href="16_generative.html">When the camera imagines</a></p></section>
<section class="stop-card"><h2>Packed</h2><p>Eight by eight pixels turn into sixty-four waves, and the fine ones are rounded. A small map goes with it that lets the window shine on a better screen.</p><p class="go-to"><a href="18_files.html">Files and proof</a></p></section>
<section class="stop-card"><h2>Sealed</h2><p>The chip signs: this came from a camera, and these steps were taken. Then the picture lies in the gallery. You look at it and say: that is how it was.</p><p>It nearly was.</p><p class="go-to"><a href="17_quality.html">Is it a good picture?</a></p></section>
</div>
</div>
