# ZED body tracking demo

`body_tracking_demo.py` is a live ZED camera demo that detects people and displays:

- 2D body skeletons and bounding boxes over the left image
- Person IDs, confidence, distance, position, and speed
- A top-down map of detected people relative to the camera
- A per-person tracking table

The demo uses the ZED SDK body-tracking API and does not require additional
machine-learning packages beyond the ZED Python API, OpenCV, and NumPy.

## Requirements

- A supported ZED camera
- ZED SDK with the Python API (`pyzed.sl`)
- Python 3
- OpenCV and NumPy
- A CUDA-capable system supported by the installed ZED SDK

Make sure the camera is not already open in another process. On Jetson
devices, system RAM and GPU memory are shared.

## Run

From this directory:

```bash
python3 body_tracking_demo.py
```

The default configuration is:

- `fast` body model
- `BODY_18` skeleton format
- `PERFORMANCE` depth mode
- `HD720` at 30 FPS

For a headless run, print tracking data instead of opening a window:

```bash
python3 body_tracking_demo.py --headless --duration 30
```

Save the final composite frame when the demo exits:

```bash
python3 body_tracking_demo.py --save-last snapshots/last.png
```

## Memory warnings

**Body tracking can use substantial RAM and GPU memory.** The ZED SDK allocates
camera, depth, and neural-network buffers in addition to the Python/OpenCV
images. On Jetson systems, the GPU shares system RAM, so available system RAM
is a useful warning that the demo may fail to start.

Start with the default settings. If the camera or body tracker reports an
out-of-memory error:

1. Close other camera, Python, CUDA, and GUI applications.
2. Use the lightest body-tracking configuration:

   ```bash
   python3 body_tracking_demo.py \
     --model fast \
     --format 18 \
     --depth-mode PERFORMANCE \
     --resolution VGA
   ```

3. Disable body fitting unless smoother skeletons are required.
4. Avoid `accurate`, `BODY_34`, and `BODY_38` until the basic configuration
   works. The accurate model and larger skeleton formats require more memory.
5. Avoid `NEURAL`, `NEURAL_LIGHT`, and `NEURAL_PLUS` depth modes when memory is
   limited; they require more free GPU memory than `PERFORMANCE`.
6. Lower `--max-range` when people do not need to be detected at long distances.

The script prints the available RAM at startup and includes the available
memory in camera/body-tracking startup errors. A warning is printed when less
than approximately 2 GB of RAM is available. This is a startup heuristic, not
a guaranteed minimum: actual usage depends on the camera resolution, depth
mode, body model, skeleton format, fitting, SDK version, and other running
processes.

If memory pressure persists, reduce resolution and model complexity before
increasing FPS. Do not assume that pausing the display releases SDK buffers;
the camera and body-tracking pipeline remain active.

## Useful options

```text
--model {fast,medium,accurate}   Body detector model
--format {18,34,38}              Number of skeleton keypoints
--confidence N                   Detection confidence threshold (0-100)
--max-range METRES               Maximum body detection range; 0 uses SDK default
--fitting                        Enable body fitting; smoother but slower
--depth-mode MODE                PERFORMANCE, QUALITY, ULTRA, or NEURAL variants
--resolution RES                 VGA, HD720, HD1080, or HD2K
--fps N                          Camera frame rate
--headless                      Do not create a display window
--duration SECONDS               Exit automatically; 0 runs until quit
--save-last PATH                 Save the final composite image on exit
```

For all options:

```bash
python3 body_tracking_demo.py --help
```

## Controls

When running with a display:

- `q` or `Esc`: quit
- `Space`: pause or resume the rendered composite
- `s`: save a snapshot under `snapshots/`

Snapshots are written to the current working directory. Ensure the process has
write permission and that saving images does not itself exhaust available disk
space during long sessions.

## Coordinate system

Reported positions are in metres relative to the camera:

- `right`: positive image-right direction
- `up`: positive upward direction
- `fwd`: positive forward direction

The top-down map uses the camera as its origin and shows the forward direction
away from the camera.
