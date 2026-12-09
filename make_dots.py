"""
Creates laser_dots.png: two bright green dots on black, sized for an iPhone
screen, to stand in for a pair of parallel lasers while prototyping.

Send it to your phone (AirDrop), open it full screen in Photos with the
brightness turned up, then measure the distance between the dot CENTRES with
a ruler and pass it to measure.py with --dot-spacing.
"""

import argparse

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--width", type=int, default=1179, help="phone screen width in pixels")
ap.add_argument("--height", type=int, default=2556, help="phone screen height in pixels")
ap.add_argument("--gap", type=int, default=800, help="pixels between dot centres")
ap.add_argument("--radius", type=int, default=45, help="dot radius in pixels")
ap.add_argument("--out", default="laser_dots.png")
args = ap.parse_args()

img = np.zeros((args.height, args.width, 3), np.uint8)
cx, cy = args.width // 2, args.height // 2
for x in (cx - args.gap // 2, cx + args.gap // 2):
    # Soft glow around a bright core, roughly like a real laser spot.
    cv2.circle(img, (x, cy), int(args.radius * 1.6), (0, 90, 0), -1, cv2.LINE_AA)
    cv2.circle(img, (x, cy), args.radius, (0, 255, 0), -1, cv2.LINE_AA)
img = cv2.GaussianBlur(img, (0, 0), 3)
cv2.imwrite(args.out, img)
print(f"Wrote {args.out}. Dot centres are {args.gap}px apart on screen.")
