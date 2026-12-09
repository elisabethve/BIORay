# Object Size Estimator (laser-dot scale)

Shows a live feed from a USB webcam (e.g. a Logitech) and estimates the size of objects in view.
The scale comes from two parallel laser dots a known distance apart. For prototyping, an iPhone
showing two green dots stands in for the lasers.

## Setup (once)
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

## Prototype with a phone
    .venv/bin/python make_dots.py      # creates laser_dots.png

1. AirDrop `laser_dots.png` to your iPhone, open it in Photos, tap once so the background goes black, and turn the brightness up.
2. Measure the distance between the dot **centres** with a ruler (about 4.4 cm on recent iPhones).
3. Lay the phone flat next to the objects you want to measure.

## Run
    .venv/bin/python measure.py --list                      # find your Logitech's camera number
    .venv/bin/python measure.py --camera 1 --dot-spacing 4.4

Options: `--dot-color green|red|blue`. If the dots aren't detected, press `m` to see the detection
mask, then lower `--min-sat` / `--min-val`. On the robot, set `--dot-spacing` to the distance between
the laser beams. See the top of `measure.py` for keyboard controls.
