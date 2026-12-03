# ZED Live Demo

`demo.py` shows a live ZED camera view with:

- GPU-colourised depth
- IMU telemetry
- Positional tracking and a top-down movement map
- Optional depth overlay, snapshots, and point-cloud saving

## Requirements

- ZED camera and ZED SDK
- Python 3 with `pyzed.sl`, OpenCV, NumPy, and CuPy

## Run

```bash
python3 demo.py
```

Useful examples:

```bash
# Run without opening a display window
python3 demo.py --headless

# Use a lower-memory configuration
python3 demo.py --depth-mode PERFORMANCE --resolution VGA
```

## Memory warning

This demo stores image and depth data on the GPU and can use significant GPU
memory. On Jetson devices, GPU and system RAM are shared. Close other
applications if the camera fails to open or CUDA reports an out-of-memory
error.

For lower memory use, choose `--depth-mode PERFORMANCE`, use a lower
resolution, and avoid saving point clouds repeatedly during long runs.

## Controls

- `q` or `Esc`: quit
- `Space`: pause
- `o`: toggle depth overlay
- `r`: reset positional tracking
- `s`: save an image, depth array, and point cloud

Use `python3 demo.py --help` to see all options.
