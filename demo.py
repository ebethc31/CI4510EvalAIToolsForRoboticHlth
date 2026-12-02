"""Cobbl3d together frankenstein that's meant to show some capabilities

Keys: q/Esc quit | space pause | o depth overlay | r reset tracking | s snapshot
"""
import argparse
import os
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cupy as cp
import cv2
import numpy as np
import pyzed.sl as sl

os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"  # cv2 import points this at an empty dir

PANEL_W, PANEL_H = 800, 450
INFO_H = 300
WINDOW = "ZED live demo (but better)"
FONT = cv2.FONT_HERSHEY_SIMPLEX
DEPTH_MODES = ["PERFORMANCE", "QUALITY", "ULTRA", "NEURAL_LIGHT", "NEURAL", "NEURAL_PLUS"]
RESOLUTIONS = ["VGA", "HD720", "HD1080", "HD2K"]
GREEN, AMBER, WHITE = (120, 230, 120), (60, 190, 255), (235, 235, 235)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--depth-mode", choices=DEPTH_MODES, default="PERFORMANCE",
                   help="NEURAL* modes need more free GPU memory than this Jetson usually has")
    p.add_argument("--resolution", choices=RESOLUTIONS, default="HD720")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--min-depth", type=float, default=0.3, help="metres; near end of the colour map")
    p.add_argument("--max-depth", type=float, default=8.0, help="metres; far end of the colour map")
    p.add_argument("--no-tracking", action="store_true", help="skip positional tracking")
    p.add_argument("--headless", action="store_true", help="no window; print stats once per second")
    p.add_argument("--duration", type=float, default=0, help="exit after N seconds (0 = until quit)")
    p.add_argument("--save-last", type=Path, help="write the last composite frame to this PNG on exit")
    return p.parse_args()


def open_camera(args):
    init = sl.InitParameters()
    init.camera_resolution = getattr(sl.RESOLUTION, args.resolution)
    init.camera_fps = args.fps
    init.depth_mode = getattr(sl.DEPTH_MODE, args.depth_mode)
    init.depth_minimum_distance = args.min_depth
    init.depth_maximum_distance = args.max_depth
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    zed = sl.Camera()
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(
            f"Error opening ZED camera: {err}\n"
            "CORRUPTED SDK / CUDA out-of-memory: use a lighter --depth-mode or free memory.\n"
            "STREAM FAILED TO START: make sure no other process (e.g. a Python REPL) holds the camera."
        )
    return zed


_depth_to_index = cp.ElementwiseKernel(
    "float32 d, float32 lo, float32 hi", "uint16 idx",
    """
    if (isfinite(d) && d > 0.0f) {
        float t = (fminf(fmaxf(d, lo), hi) - lo) / (hi - lo);
        idx = 1 + (unsigned short)((1.0f - t) * 255.0f);
    } else {
        idx = 0;
    }
    """,
    "depth_to_index",
)


def make_lut():
    """Returns (256-row ramp for the colour bar, GPU table whose row 0 is black for invalid depth)."""
    ramp = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    turbo = cv2.applyColorMap(ramp, cv2.COLORMAP_TURBO).reshape(256, 3)
    return turbo, cp.asarray(np.vstack([np.zeros((1, 3), np.uint8), turbo]))


def colorize_depth(depth, lut_gpu, d_min, d_max):
    """Near = red, far = blue, invalid = black. Runs on the GPU; returns (BGR image, valid fraction)."""
    idx = _depth_to_index(depth, np.float32(d_min), np.float32(d_max))
    bgr = cp.asnumpy(lut_gpu[idx])
    return bgr, float(bgr[::4, ::4].any(axis=2).mean())


def patch_distance(depth, x, y, r=4):
    patch = cp.asnumpy(depth[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1])
    vals = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(vals)) if vals.size else None


def draw_text(img, text, org, color=WHITE, scale=0.55):
    cv2.putText(img, text, (org[0] + 1, org[1] + 1), FONT, scale, (0, 0, 0), 1, cv2.LINE_AA)  # same thickness keeps glyph advance aligned
    cv2.putText(img, text, org, FONT, scale, color, 1, cv2.LINE_AA)


def draw_probe(img, x, y, dist):
    cv2.drawMarker(img, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
    label = f"{dist:.2f} m" if dist is not None else "no depth"
    draw_text(img, label, (min(x + 14, PANEL_W - 110), max(y - 10, 20)), AMBER, 0.65)


def draw_colorbar(img, lut, d_min, d_max):
    bar = cv2.resize(lut[::-1].reshape(256, 1, 3), (16, PANEL_H - 100), interpolation=cv2.INTER_LINEAR)
    x0 = PANEL_W - 70
    img[50:50 + bar.shape[0], x0:x0 + 16] = bar
    draw_text(img, f"{d_min:g} m", (x0 - 6, 42), WHITE, 0.45)
    draw_text(img, f"{d_max:g} m", (x0 - 6, PANEL_H - 38), WHITE, 0.45)


def read_telemetry(zed, sensors):
    if zed.get_sensors_data(sensors, sl.TIME_REFERENCE.IMAGE) != sl.ERROR_CODE.SUCCESS:
        return None
    imu = sensors.get_imu_data()
    return {
        "euler": imu.get_pose().get_euler_angles(radian=False),
        "gyro": imu.get_angular_velocity(),
        "accel": imu.get_linear_acceleration(),
        "temp": sensors.get_temperature_data().get(sl.SENSOR_LOCATION.IMU),
        "pressure": sensors.get_barometer_data().pressure,
    }


def render_info(lines):
    panel = np.full((INFO_H, PANEL_W, 3), 24, np.uint8)
    for i, (text, color) in enumerate(lines):
        draw_text(panel, text, (14, 26 + i * 23), color)
    return panel


def render_map(trail, heading, enabled):
    panel = np.full((INFO_H, PANEL_W, 3), 24, np.uint8)
    draw_text(panel, "Top-down track (forward = up)", (14, 24))
    if not trail:
        draw_text(panel, "waiting for tracking" if enabled else "tracking off", (14, 52), AMBER)
        return panel
    pts = np.array(trail, dtype=np.float32)
    lo, hi = pts.min(0), pts.max(0)
    center = (lo + hi) / 2
    span = np.maximum(hi - lo, 2.0)
    scale = min((PANEL_W - 80) / span[0], (INFO_H - 90) / span[1])
    mid = np.array([PANEL_W / 2, INFO_H / 2 + 12], np.float32)
    to_px = lambda p: ((p - center) * scale + mid).astype(np.int32)  # noqa: E731

    step = next(s for s in (0.5, 1, 2, 5, 10, 20, 50) if s * scale >= 40)
    for gx in np.arange(np.ceil((center[0] - mid[0] / scale) / step) * step, center[0] + mid[0] / scale, step):
        x = int(to_px(np.array([gx, center[1]]))[0])
        cv2.line(panel, (x, 36), (x, INFO_H - 1), (45, 45, 45), 1)
    for gz in np.arange(np.ceil((center[1] - mid[1] / scale) / step) * step, center[1] + mid[1] / scale, step):
        y = int(to_px(np.array([center[0], gz]))[1])
        if 36 <= y < INFO_H:
            cv2.line(panel, (0, y), (PANEL_W - 1, y), (45, 45, 45), 1)
    draw_text(panel, f"grid {step:g} m", (PANEL_W - 110, 24), (150, 150, 150), 0.45)

    px = to_px(pts)
    cv2.polylines(panel, [px.reshape(-1, 1, 2)], False, (255, 200, 80), 2, cv2.LINE_AA)
    cur = px[-1]
    cv2.circle(panel, tuple(int(v) for v in cur), 6, (80, 80, 255), -1, cv2.LINE_AA)
    tip = cur + (np.array(heading) * 28).astype(np.int32)
    cv2.arrowedLine(panel, tuple(int(v) for v in cur), tuple(int(v) for v in tip), (80, 80, 255), 2, cv2.LINE_AA)
    return panel

def save_point_cloud(zed):
    save_dir = Path("snapshots")
    
    image = sl.Mat()
    point_cloud = sl.Mat()
    
    if zed.grab() != sl.ERROR_CODE.SUCCESS:
    	raise RuntimeError("Womp Womp no Worky")
    	
    zed.retrieve_image(image,sl.VIEW.LEFT)
    zed.retrieve_measure(
    	point_cloud,
    	sl.MEASURE.XYZRGBA
    )
    
    frame = cv2.cvtColor(
    	image.get_data(),
    	cv2.COLOR_BGRA2BGR
    )
    
    points = point_cloud.get_data()
    xyz = points[:, :, :3].copy()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    image_path = save_dir / f"image_{timestamp}.png"
    cv2.imwrite(str(image_path), frame)
    
    cloud_path = save_dir / f"cloud_{timestamp}.ply"
    result = point_cloud.write(str(cloud_path))
    
    if result != sl.ERROR_CODE.SUCCESS:
    	raise RuntimeError(f"Point cloud save failed: {result}")
    
    print(f"Image saved: {image_path}")
    print(f"Point cloud saved: {cloud_path}")
    
    return xyz, frame
    


def save_snapshot(composite, depth_gpu):
    out = Path("snapshots")
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(str(out / f"zed_{stamp}.png"), composite)
    
    
    if depth_gpu is not None:
        np.save(out / f"zed_{stamp}_depth_m.npy", cp.asnumpy(depth_gpu))
    print(f"Saved snapshots/zed_{stamp}.png")


def main():
    args = parse_args()
    zed = open_camera(args)
    cfg = zed.get_camera_information().camera_configuration
    serial = zed.get_camera_information().serial_number
    tracking = not args.no_tracking and zed.enable_positional_tracking(sl.PositionalTrackingParameters()) == sl.ERROR_CODE.SUCCESS
    lut, lut_gpu = make_lut()
    panel_res = sl.Resolution(PANEL_W, PANEL_H)
    colorize_depth(cp.ones((PANEL_H, PANEL_W), cp.float32), lut_gpu, args.min_depth, args.max_depth)  # compile the kernel up front

    image, depth, pose, sensors = sl.Mat(), sl.Mat(), sl.Pose(), sl.SensorsData()
    rt = sl.RuntimeParameters()
    state = {"mouse": None, "paused": False, "overlay": False}
    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        cv2.setMouseCallback(WINDOW, lambda e, x, y, f, p: state.update(mouse=(x, y)))

    trail, traveled, prev_pos, heading, track_state = deque(maxlen=3000), 0.0, None, (0.0, -1.0), "OFF"
    loop_ms = deque(maxlen=30)
    composite, d, failures = None, None, 0
    start = last_print = time.perf_counter()
    model = str(zed.get_camera_information().camera_model).split(".")[-1]
    print(f"{model} S/N {serial} {cfg.resolution.width}x{cfg.resolution.height}@{cfg.fps:g} depth={args.depth_mode}")

    try:
        while True:
            t0 = time.perf_counter()
            if zed.grab(rt) != sl.ERROR_CODE.SUCCESS:
                failures += 1
                if failures > 30:
                    raise SystemExit("Camera stopped delivering frames.")
                continue
            failures = 0

            if tracking:
                track_state = str(zed.get_position(pose, sl.REFERENCE_FRAME.WORLD)).split(".")[-1]
                if track_state == "OK":
                    pos = pose.get_translation().get()
                    trail.append((float(pos[0]), float(pos[2])))
                    if prev_pos is not None:
                        traveled += float(np.linalg.norm(pos - prev_pos))
                    prev_pos = pos
                    fwd = pose.get_rotation_matrix().r @ np.array([0.0, 0.0, -1.0])
                    heading = (float(fwd[0]), float(fwd[2])) if np.hypot(fwd[0], fwd[2]) > 1e-3 else heading

            if not state["paused"] or composite is None:
                zed.retrieve_image(image, sl.VIEW.LEFT, sl.MEM.GPU, panel_res)
                zed.retrieve_measure(depth, sl.MEASURE.DEPTH, sl.MEM.GPU, panel_res)
                left_gpu, d = image.get_data(memory_type=sl.MEM.GPU), depth.get_data(memory_type=sl.MEM.GPU)

                left = np.ascontiguousarray(cp.asnumpy(left_gpu[:, :, :3]))
                depth_panel, valid_pct = colorize_depth(d, lut_gpu, args.min_depth, args.max_depth)
                if state["overlay"]:
                    left = cv2.addWeighted(left, 0.5, depth_panel, 0.5, 0)
                draw_colorbar(depth_panel, lut, args.min_depth, args.max_depth)

                mx, my = state["mouse"] or (PANEL_W // 2, PANEL_H // 2)
                mx, my = (mx % PANEL_W, my) if my < PANEL_H else (PANEL_W // 2, PANEL_H // 2)
                dist = patch_distance(d, mx, my)
                draw_probe(left, mx, my, dist)
                draw_probe(depth_panel, mx, my, dist)

                tele = read_telemetry(zed, sensors)
                loop_fps = 1000 / (sum(loop_ms) / len(loop_ms)) if loop_ms else 0.0
                draw_text(left, f"LEFT  {loop_fps:4.1f} fps", (12, 28), GREEN, 0.7)
                draw_text(depth_panel, f"DEPTH  {valid_pct * 100:3.0f}% valid", (12, 28), GREEN, 0.7)

                lines = [
                    (f"{model}  S/N {serial}  {cfg.resolution.width}x{cfg.resolution.height}", WHITE),
                    (f"depth mode {args.depth_mode}  camera {zed.get_current_fps():.1f} fps  loop {np.mean(loop_ms) if loop_ms else 0:.1f} ms", WHITE),
                    ("", WHITE),
                ]
                if tele:
                    r, p_, y = tele["euler"]
                    lines += [
                        (f"IMU euler  {r:7.1f} {p_:7.1f} {y:7.1f} deg", GREEN),
                        (f"gyro      {tele['gyro'][0]:7.2f} {tele['gyro'][1]:7.2f} {tele['gyro'][2]:7.2f} deg/s", GREEN),
                        (f"accel     {tele['accel'][0]:7.2f} {tele['accel'][1]:7.2f} {tele['accel'][2]:7.2f} m/s^2", GREEN),
                        (f"temp {tele['temp']:.1f} C   pressure {tele['pressure']:.1f} hPa", GREEN),
                    ]
                else:
                    lines.append(("sensors unavailable", AMBER))
                lines.append(("", WHITE))
                if tracking:
                    pos_txt = " ".join(f"{v:6.2f}" for v in prev_pos) if prev_pos is not None else "   --"
                    lines += [
                        (f"tracking {track_state}", GREEN if track_state == "OK" else AMBER),
                        (f"position  {pos_txt} m   travelled {traveled:.2f} m", WHITE),
                    ]
                lines += [("", WHITE), ("q quit | space pause | o overlay | r reset track | s snapshot", (150, 150, 150))]

                composite = np.vstack([np.hstack([left, depth_panel]), np.hstack([render_info(lines), render_map(trail, heading, tracking)])])

                now = time.perf_counter()
                if args.headless and now - last_print >= 1.0:
                    last_print = now
                    print(f"{loop_fps:5.1f} fps | probe {dist if dist is None else round(dist, 2)} m | "
                          f"valid {valid_pct * 100:.0f}% | track {track_state} | travelled {traveled:.2f} m")

            if not args.headless:
                cv2.imshow(WINDOW, composite)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord(" "):
                    state["paused"] = not state["paused"]
                elif key == ord("o"):
                    state["overlay"] = not state["overlay"]
                elif key == ord("s"):
                    save_snapshot(composite, d)
                    
                    save_point_cloud(zed)
                    
                elif key == ord("r") and tracking:
                    zed.reset_positional_tracking(sl.Transform())
                    trail.clear()
                    traveled, prev_pos = 0.0, None

            loop_ms.append((time.perf_counter() - t0) * 1000)
            if args.duration and time.perf_counter() - start >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if args.save_last and composite is not None:
            cv2.imwrite(str(args.save_last), composite)
        if tracking:
            zed.disable_positional_tracking()
        zed.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
