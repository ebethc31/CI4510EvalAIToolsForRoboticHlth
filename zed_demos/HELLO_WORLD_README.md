# ZED Hello World Demo

`hello_world.py` displays a live ZED camera image with depth, IMU telemetry,
and optional positional tracking.

## Requirements

- ZED camera and ZED SDK
- Python 3 with `pyzed.sl`, OpenCV, NumPy, and CuPy

## Run

```bash
python3 hello_world.py
```

For a headless run:

```bash
python3 hello_world.py --headless
```

## Memory warning

Depth processing uses GPU memory. On Jetson devices, GPU and system RAM are
shared. If the demo fails to start, close other applications and try:

```bash
python3 hello_world.py --depth-mode PERFORMANCE --resolution VGA
```

## Controls

- `q` or `Esc`: quit
- `Space`: pause
- `o`: toggle depth overlay
- `r`: reset tracking
- `s`: save a snapshot
