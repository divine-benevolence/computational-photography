---
title: The Film
dek: "A dark room, a shaking hand and thirty-seven electrons. The film follows one single picture from the button to the finished file, and gives it a score after every step."
wide: true
bodyclass: no-terms
ten: |
  In a dark room the phone takes sixteen pictures instead of one. Every single one is bad, full of coloured sprinkles. But the sprinkles are somewhere else each time, and the table is always in the same place.

  If you lay all sixteen on top of each other, the sprinkles cancel out and the table stays. It is a bit like sixteen witnesses: each one is wrong about something else, and what all of them say is probably true.
try: "Watch the scene with the sixteen pictures again and stop it. Can you say what is in the picture from one frame alone? What do you recognize first?"
src: [blender, pocket-tts, tts-voices, ffmpeg]
---
{% include video.html %}

## How it was made

The still life, the lens, the sensor and the stack of prints were modelled and rendered in Blender. The pictures inside the film are the ones from the chapters: made by the simulated camera of this guide, with the scores it really got. The voice is synthetic: Pocket TTS by Kyutai, an open speech model that runs on an ordinary processor, with the timbre of Bill Boerst (public domain). A speech recognizer has listened to every scene and compared it with the script. The program that puts it all together is in [`tools/film`](https://github.com/divine-benevolence/computational-photography/tree/main/tools/film).

## The text

{% include transcript.html %}
