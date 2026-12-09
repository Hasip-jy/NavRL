#!/usr/bin/env python3
"""Extract N evenly spaced frames from an mp4 into one horizontal/grid JPEG preview.
usage: video_strip.py in.mp4 out.jpg [n=4] [cols=2]"""
import sys

import imageio
import numpy as np
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
cols = int(sys.argv[4]) if len(sys.argv) > 4 else 2
r = imageio.get_reader(src)
frames = [f for f in r]
idx = np.linspace(0, len(frames) - 1, n).astype(int)
ims = [Image.fromarray(frames[i]) for i in idx]
w, h = ims[0].size
s = 0.5 if w > 1000 else 1.0
ims = [im.resize((int(w * s), int(h * s))) for im in ims]
w, h = ims[0].size
rows = (n + cols - 1) // cols
canvas = Image.new("RGB", (w * cols, h * rows))
for k, im in enumerate(ims):
    canvas.paste(im, ((k % cols) * w, (k // cols) * h))
canvas.save(dst, quality=88)
print(len(frames), "frames ->", dst)
