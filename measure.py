"""
Live object-size estimator using two parallel "laser" dots as the scale.

How it works
------------
Two laser pointers mounted exactly parallel, a fixed distance apart (e.g.
10 cm), always put their dots that same distance apart on whatever surface
they hit, however far away it is. So each frame the app:

  1. finds the two brightest coloured dots (green by default),
  2. computes pixels-per-cm = (pixel distance between dots) / (real spacing),
  3. outlines other objects and reports width x height in cm.

While prototyping, a phone showing two dots (see make_dots.py) stands in for
the lasers. If no dots are visible, press `c`, drag a line across something of
known length, and type that length into the terminal.

For accurate results the measured objects must be at about the same distance
from the camera as the surface the dots land on, and that surface should face
the camera squarely.

Controls (click the video window first)
---------------------------------------
  drag mouse   measure a line (a ruler)
  c            calibrate manually: drag over a known length, then type it in the terminal
  l            lock / unlock the current scale (keeps working if the dots disappear)
  m            show / hide the dot-detection mask (for tuning)
  o            toggle automatic object outlines
  [ / ]        decrease / increase the minimum object size
  s            save a snapshot PNG
  q or Esc     quit
"""

import argparse
import time

import cv2
import numpy as np

WINDOW = "Object Size Estimator"
MASK_WINDOW = "Dot detection mask"

# OpenCV hue runs 0-179. Each colour is a list of (low, high) hue ranges.
HUE_RANGES = {
    "green": [(35, 95)],
    "red": [(0, 10), (170, 179)],
    "blue": [(95, 130)],
}


# --------------------------------------------------------------------------
# Camera helpers
# --------------------------------------------------------------------------
def open_camera(index, width, height):
    backend = cv2.CAP_AVFOUNDATION if hasattr(cv2, "CAP_AVFOUNDATION") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def list_cameras(max_index=6):
    print("Probing camera indexes...")
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok:
                h, w = frame.shape[:2]
                print(f"  camera {i}: available ({w}x{h})")
            cap.release()
    print("Run again with --camera N to pick one.")


# --------------------------------------------------------------------------
# Scale
# --------------------------------------------------------------------------
class Scale:
    """Keeps a smoothed pixels-per-cm value."""

    def __init__(self):
        self.px_per_cm = None
        self.source = "none"
        self.locked = False

    def update_from_dots(self, px_per_cm):
        if self.locked:
            return
        if self.px_per_cm is None or self.source != "dots":
            self.px_per_cm = px_per_cm
        else:  # exponential smoothing to stop numbers jittering
            self.px_per_cm = 0.8 * self.px_per_cm + 0.2 * px_per_cm
        self.source = "dots"

    def set_manual(self, px_per_cm):
        self.px_per_cm = px_per_cm
        self.source = "manual"
        self.locked = True


# --------------------------------------------------------------------------
# Dot detection
# --------------------------------------------------------------------------
def dot_mask(frame, color, min_sat, min_val):
    """Binary mask of pixels that look like a laser dot of the given colour."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    hue_ok = np.zeros_like(h, dtype=bool)
    for lo, hi in HUE_RANGES[color]:
        hue_ok |= (h >= lo) & (h <= hi)
    colored = (hue_ok & (s >= min_sat) & (v >= min_val)).astype(np.uint8) * 255

    # Real lasers (and bright phone screens) often over-expose to a white
    # centre with a coloured halo. Keep white pixels that sit inside a halo.
    halo = cv2.dilate(colored, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=2)
    core = ((v >= 230) & (s < min_sat)).astype(np.uint8) * 255
    mask = colored | (core & halo)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # remove speckle
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # fill small holes
    return mask


def detect_dots(mask, min_dot_area=12):
    """Returns the two best dot candidates as [(x, y, radius), ...] (0-2 items)."""
    frame_area = mask.shape[0] * mask.shape[1]
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cands = []
    for i in range(1, n):  # 0 is background
        x, y, w, h, area = stats[i]
        if area < min_dot_area or area > 0.01 * frame_area:
            continue
        aspect = w / h
        fill = area / float(w * h)
        if not (0.4 <= aspect <= 2.5) or fill < 0.4:  # dots are roughly round
            continue
        cx, cy = centroids[i]
        cands.append((area, (float(cx), float(cy), float(np.sqrt(area / np.pi)))))
    cands.sort(key=lambda c: c[0], reverse=True)
    return [c[1] for c in cands[:2]]


def scale_from_dots(dots, spacing_cm):
    if len(dots) != 2:
        return None
    (x1, y1, _), (x2, y2, _) = dots
    d = np.hypot(x2 - x1, y2 - y1)
    return d / spacing_cm if d > 5 else None


# --------------------------------------------------------------------------
# Object detection
# --------------------------------------------------------------------------
def find_objects(frame, min_area_px, dots):
    """Finds object outlines; returns list of cv2.minAreaRect results."""
    # Look for edges in brightness AND in each colour channel, since objects
    # underwater often differ from the bottom more in colour than in brightness.
    # Each channel gets a local-contrast boost (murky water flattens everything)
    # and edge thresholds chosen from that frame rather than fixed numbers.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    edges = np.zeros_like(gray)
    for ch in (gray, *cv2.split(frame)):
        blurred = cv2.GaussianBlur(clahe.apply(ch), (7, 7), 0)
        med = float(np.median(blurred))
        edges |= cv2.Canny(blurred, int(max(10, 0.5 * med)), int(min(255, max(30, 1.0 * med))))
    edges = cv2.dilate(edges, None, iterations=2)
    edges = cv2.erode(edges, None, iterations=2)  # close gaps without growing outlines

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape[:2]
    rects = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area_px:
            continue
        rect = cv2.minAreaRect(cnt)
        (cx, cy), (rw, rh), _ = rect
        if rw > 0.95 * w or rh > 0.95 * h:  # the frame border
            continue
        # Skip outlines that are just a laser dot (or its glow).
        if any(np.hypot(cx - dx, cy - dy) < 3 * r and max(rw, rh) < 8 * r for dx, dy, r in dots):
            continue
        rects.append(rect)
    return rects


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def put_label(img, text, org, color=(255, 255, 255), scale=0.6):
    x, y = int(org[0]), int(org[1])
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (x - 3, y - th - 5), (x + tw + 3, y + base), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def fmt_len(px, scale):
    if scale.px_per_cm is None:
        return f"{px:.0f}px"
    cm = px / scale.px_per_cm
    return f"{cm * 10:.0f}mm" if cm < 1 else f"{cm:.1f}cm"


def draw_object(img, rect, scale):
    box = cv2.boxPoints(rect).astype(int)
    cv2.drawContours(img, [box], 0, (0, 200, 0), 2)
    side_a = np.linalg.norm(box[0] - box[1])
    side_b = np.linalg.norm(box[1] - box[2])
    put_label(img, fmt_len(side_a, scale), (box[0] + box[1]) / 2, (120, 255, 120))
    put_label(img, fmt_len(side_b, scale), (box[1] + box[2]) / 2, (120, 255, 120))


def draw_dots(img, dots, spacing_cm):
    for x, y, r in dots:
        cv2.circle(img, (int(x), int(y)), int(r) + 8, (0, 255, 255), 2)
    if len(dots) == 2:
        p1 = (int(dots[0][0]), int(dots[0][1]))
        p2 = (int(dots[1][0]), int(dots[1][1]))
        cv2.line(img, p1, p2, (0, 255, 255), 1, cv2.LINE_AA)
        put_label(img, f"ref {spacing_cm:g}cm", ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 - 12),
                  (0, 255, 255), 0.5)


class Ruler:
    def __init__(self):
        self.start = None
        self.end = None
        self.dragging = False
        self.finished = False

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start, self.end, self.dragging, self.finished = (x, y), (x, y), True, False
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.end, self.dragging, self.finished = (x, y), False, True

    def length_px(self):
        if self.start is None:
            return 0.0
        return float(np.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1]))


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="camera index (see --list)")
    ap.add_argument("--list", action="store_true", help="list available cameras and exit")
    ap.add_argument("--dot-spacing", type=float, default=10.0,
                    help="real centre-to-centre distance between the two dots, in cm (measure it!)")
    ap.add_argument("--dot-color", choices=sorted(HUE_RANGES), default="green")
    ap.add_argument("--min-sat", type=int, default=90, help="min colour saturation for a dot (0-255)")
    ap.add_argument("--min-val", type=int, default=120, help="min brightness for a dot (0-255)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    if args.list:
        list_cameras()
        return

    cap = open_camera(args.camera, args.width, args.height)
    if cap is None:
        print(f"Could not open camera {args.camera}. Try --list, and check macOS "
              "System Settings > Privacy & Security > Camera for your terminal/VS Code.")
        return

    scale = Scale()
    ruler = Ruler()
    show_objects = True
    show_mask = False
    min_area = 2000
    calibrating = False
    fps, last = 0.0, time.time()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, ruler.on_mouse)
    print(__doc__.split("Controls")[1])

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lost camera feed.")
            break
        view = frame.copy()

        mask = dot_mask(frame, args.dot_color, args.min_sat, args.min_val)
        dots = detect_dots(mask)
        dot_scale = scale_from_dots(dots, args.dot_spacing)
        if dot_scale:
            scale.update_from_dots(dot_scale)
        draw_dots(view, dots, args.dot_spacing)

        if show_objects:
            for rect in find_objects(frame, min_area, dots):
                draw_object(view, rect, scale)

        # Ruler / manual calibration
        if ruler.start is not None:
            color = (0, 200, 255) if calibrating else (255, 0, 255)
            cv2.line(view, ruler.start, ruler.end, color, 2)
            for p in (ruler.start, ruler.end):
                cv2.circle(view, p, 4, color, -1)
            put_label(view, fmt_len(ruler.length_px(), scale), ruler.end, color)

        if calibrating and ruler.finished and ruler.length_px() > 10:
            cv2.imshow(WINDOW, view)
            cv2.waitKey(1)
            try:
                known = float(input("Known length of the line you drew, in cm: "))
                scale.set_manual(ruler.length_px() / known)
                print(f"Calibrated: {scale.px_per_cm:.2f} px/cm (scale locked; press l to unlock)")
            except ValueError:
                print("Not a number; calibration cancelled.")
            calibrating = False
            ruler.finished = False

        # Status bar
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        if scale.px_per_cm:
            status = f"scale {scale.px_per_cm:.1f}px/cm ({scale.source}{', locked' if scale.locked else ''})"
        else:
            status = "NO SCALE: show the two dots or press c"
        if len(dots) < 2 and scale.px_per_cm and not scale.locked:
            status += f"  [{len(dots)}/2 dots seen - using last scale]"
        if calibrating:
            status = "CALIBRATE: drag across an object of known length"
        put_label(view, f"{status}   |   {fps:.0f} fps   |   min size {min_area}px", (10, 25))

        cv2.imshow(WINDOW, view)
        if show_mask:
            cv2.imshow(MASK_WINDOW, mask)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("o"):
            show_objects = not show_objects
        elif key == ord("m"):
            show_mask = not show_mask
            if not show_mask:
                cv2.destroyWindow(MASK_WINDOW)
        elif key == ord("l"):
            scale.locked = not scale.locked
            print("Scale locked" if scale.locked else "Scale unlocked")
        elif key == ord("c"):
            calibrating = True
            ruler.start = None
            print("Drag a line across something of known length...")
        elif key == ord("]"):
            min_area = int(min_area * 1.5)
        elif key == ord("["):
            min_area = max(200, int(min_area / 1.5))
        elif key == ord("s"):
            name = time.strftime("snapshot_%Y%m%d_%H%M%S.png")
            cv2.imwrite(name, view)
            print(f"Saved {name}")
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
