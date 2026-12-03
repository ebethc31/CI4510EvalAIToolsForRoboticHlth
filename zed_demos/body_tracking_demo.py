"""Live ZED body tracking demo: 3D skeletons on the left image, a per-person table and a top-down map.

Uses the SDK's built-in body tracking (no extra packages beyond pyzed/OpenCV). Positions are in metres,
relative to the camera: right, up and forward.

Keys: q/Esc quit | space pause | s snapshot
"""
import argparse
import os
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyzed.sl as sl

os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"  # cv2 import points this at an empty dir

IMG_W, IMG_H = 960, 540
SIDE_W, MAP_H = 420, 300
TABLE_H = IMG_H - MAP_H
WINDOW = "ZED body tracking"
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GRAY, GREEN, AMBER = (235, 235, 235), (150, 150, 150), (120, 230, 120), (60, 190, 255)

MODELS = {
    "fast": sl.BODY_TRACKING_MODEL.HUMAN_BODY_FAST,
    "medium": sl.BODY_TRACKING_MODEL.HUMAN_BODY_MEDIUM,
    "accurate": sl.BODY_TRACKING_MODEL.HUMAN_BODY_ACCURATE,
}
FORMATS = {
    "18": (sl.BODY_FORMAT.BODY_18, sl.BODY_18_BONES),
    "34": (sl.BODY_FORMAT.BODY_34, sl.BODY_34_BONES),
    "38": (sl.BODY_FORMAT.BODY_38, sl.BODY_38_BONES),
}
DEPTH_MODES = ["PERFORMANCE", "QUALITY", "ULTRA", "NEURAL_LIGHT", "NEURAL", "NEURAL_PLUS"]
RESOLUTIONS = ["VGA", "HD720", "HD1080", "HD2K"]


@dataclass
class Person:
    id: int
    position: np.ndarray   # (3,) metres: x right, y down, z forward (IMAGE coordinate system)
    velocity: np.ndarray   # (3,) m/s, same axes
    kp2d: np.ndarray       # (N, 2) pixels in the camera image; NaN or negative when not detected
    kp_conf: np.ndarray    # (N,)
    bbox2d: np.ndarray     # (4, 2) corner pixels
    confidence: float
    moving: bool

    @property
    def located(self):
        return bool(np.isfinite(self.position).all())

    @property
    def distance(self):
        return float(np.linalg.norm(self.position))

    @property
    def speed(self):
        return float(np.linalg.norm(self.velocity)) if np.isfinite(self.velocity).all() else 0.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=list(MODELS), default="fast", help="accurate needs far more memory than fast")
    p.add_argument("--format", choices=list(FORMATS), default="18", help="number of skeleton keypoints")
    p.add_argument("--confidence", type=float, default=40, help="detection confidence threshold, 0-100")
    p.add_argument("--max-range", type=float, default=0, help="metres; 0 = SDK default")
    p.add_argument("--fitting", action="store_true", help="enable body fitting (smoother skeletons, slower)")
    p.add_argument("--depth-mode", choices=DEPTH_MODES, default="PERFORMANCE",
                   help="NEURAL* modes need more free GPU memory than this Jetson usually has")
    p.add_argument("--resolution", choices=RESOLUTIONS, default="HD720")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--headless", action="store_true", help="no window; print people once per second")
    p.add_argument("--duration", type=float, default=0, help="exit after N seconds (0 = until quit)")
    p.add_argument("--save-last", type=Path, help="write the last composite frame to this PNG on exit")
    return p.parse_args()


def mem_available_mb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) // 1024
    return -1


def open_camera(args):
    init = sl.InitParameters()
    init.camera_resolution = getattr(sl.RESOLUTION, args.resolution)
    init.camera_fps = args.fps
    init.depth_mode = getattr(sl.DEPTH_MODE, args.depth_mode)
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
    zed = sl.Camera()
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(
            f"Error opening ZED camera: {err} ({mem_available_mb()} MB RAM available)\n"
            "NO GPU COMPATIBLE / CORRUPTED SDK: out of shared GPU memory; close other apps or use a lighter setting.\n"
            "STREAM FAILED TO START: make sure no other process (e.g. a Python REPL) holds the camera."
        )
    return zed


def start_body_tracking(zed, args):
    err = zed.enable_positional_tracking(sl.PositionalTrackingParameters())
    if err != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(f"Positional tracking failed: {err}")
    params = sl.BodyTrackingParameters()
    params.enable_tracking = True
    params.enable_body_fitting = args.fitting
    params.detection_model = MODELS[args.model]
    params.body_format = FORMATS[args.format][0]
    if args.max_range > 0:
        params.max_range = args.max_range
    err = zed.enable_body_tracking(params)
    if err != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(
            f"Body tracking failed to start: {err} ({mem_available_mb()} MB RAM available)\n"
            "Out of memory is the usual cause here; close other apps or use --model fast --format 18."
        )


def to_person(body):
    return Person(
        id=int(body.id),
        position=np.array(body.position, dtype=np.float32),
        velocity=np.array(body.velocity, dtype=np.float32),
        kp2d=np.array(body.keypoint_2d, dtype=np.float32),
        kp_conf=np.array(body.keypoint_confidence, dtype=np.float32),
        bbox2d=np.array(body.bounding_box_2d, dtype=np.float32),
        confidence=float(body.confidence),
        moving=body.action_state == sl.OBJECT_ACTION_STATE.MOVING,
    )


def person_color(pid):
    hue = np.uint8([[[(pid * 47) % 180, 190, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hue, cv2.COLOR_HSV2BGR)[0, 0])


def draw_text(img, text, org, color=WHITE, scale=0.55):
    cv2.putText(img, text, (org[0] + 1, org[1] + 1), FONT, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, 1, cv2.LINE_AA)


def draw_person(img, person, bones, scale):
    color = person_color(person.id)
    kp = person.kp2d * scale
    ok = np.isfinite(kp).all(axis=1) & (kp >= 0).all(axis=1) & (np.nan_to_num(person.kp_conf) > 0)
    for a, b in bones:
        i, j = a.value, b.value
        if i < len(ok) and j < len(ok) and ok[i] and ok[j]:
            cv2.line(img, tuple(int(v) for v in kp[i]), tuple(int(v) for v in kp[j]), color, 2, cv2.LINE_AA)
    for pt in kp[ok]:
        cv2.circle(img, (int(pt[0]), int(pt[1])), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (int(pt[0]), int(pt[1])), 4, color, 1, cv2.LINE_AA)

    box = (person.bbox2d * scale)
    if np.isfinite(box).all():
        cv2.polylines(img, [box.astype(np.int32).reshape(-1, 1, 2)], True, color, 1, cv2.LINE_AA)
        label = f"ID {person.id}  {person.distance:.2f} m" if person.located else f"ID {person.id}"
        draw_text(img, label, (int(box[:, 0].min()), max(int(box[:, 1].min()) - 6, 16)), color, 0.6)


def render_map(people, h_fov_deg):
    panel = np.full((MAP_H, SIDE_W, 3), 24, np.uint8)
    draw_text(panel, "Top-down (camera at bottom)", (12, 22))
    origin = np.array([SIDE_W / 2, MAP_H - 16.0])
    far = max((float(p.position[2]) for p in people if p.located), default=0.0)
    span = float(np.clip(np.ceil(far + 0.5), 3, 12))
    scale = (MAP_H - 56) / span
    half = np.radians(h_fov_deg) / 2
    o = (int(origin[0]), int(origin[1]))

    for edge in (-half, half):
        end = origin + np.array([np.sin(edge), -np.cos(edge)]) * span * scale
        cv2.line(panel, o, (int(end[0]), int(end[1])), (70, 70, 70), 1, cv2.LINE_AA)
    step = 1 if span <= 6 else 2
    for r in range(step, int(span) + 1, step):
        radius = int(r * scale)
        cv2.ellipse(panel, o, (radius, radius), 0, -90 - h_fov_deg / 2, -90 + h_fov_deg / 2, (55, 55, 55), 1, cv2.LINE_AA)
        draw_text(panel, f"{r} m", (o[0] + 4, o[1] - radius - 3), GRAY, 0.4)

    for p in people:
        if not p.located:
            continue
        color = person_color(p.id)
        pt = (int(origin[0] + p.position[0] * scale), int(origin[1] - p.position[2] * scale))
        if p.speed > 0.1:
            tip = (int(pt[0] + p.velocity[0] * scale), int(pt[1] - p.velocity[2] * scale))
            cv2.arrowedLine(panel, pt, tip, color, 2, cv2.LINE_AA, tipLength=0.3)
        cv2.circle(panel, pt, 8, color, -1, cv2.LINE_AA)
        draw_text(panel, str(p.id), (pt[0] + 11, pt[1] + 5), WHITE, 0.5)
    cv2.circle(panel, o, 5, WHITE, -1, cv2.LINE_AA)
    return panel


def render_table(people):
    panel = np.full((TABLE_H, SIDE_W, 3), 24, np.uint8)
    cols = [12, 52, 118, 184, 250, 318]
    for x, name in zip(cols, ["ID", "dist", "right", "up", "fwd", "m/s"]):
        draw_text(panel, name, (x, 22), GRAY, 0.5)
    if not people:
        draw_text(panel, "No people detected", (12, 56), AMBER)
        return panel
    max_rows = (TABLE_H - 40) // 22 - 1
    for row, p in enumerate(sorted(people, key=lambda q: q.distance if q.located else 1e9)[:max_rows]):
        y = 48 + row * 22
        color = GREEN if p.moving else WHITE
        values = [str(p.id)] + (
            [f"{p.distance:.2f}", f"{p.position[0]:+.2f}", f"{-p.position[1]:+.2f}", f"{p.position[2]:.2f}"]
            if p.located else ["--"] * 4
        ) + [f"{p.speed:.2f}"]
        for x, text in zip(cols, values):
            draw_text(panel, text, (x, y), color, 0.5)
    if len(people) > max_rows:
        draw_text(panel, f"+{len(people) - max_rows} more", (12, TABLE_H - 12), GRAY, 0.45)
    return panel


def compose(image, people, bones, scale, h_fov_deg, status):
    view = image.copy()
    for p in people:
        draw_person(view, p, bones, scale)
    draw_text(view, status, (12, 26), GREEN, 0.7)
    if not people:
        draw_text(view, "No people detected", (12, 54), AMBER, 0.6)
    return np.hstack([view, np.vstack([render_map(people, h_fov_deg), render_table(people)])])


def save_snapshot(composite):
    out = Path("snapshots")
    out.mkdir(exist_ok=True)
    path = out / f"bodies_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    cv2.imwrite(str(path), composite)
    print(f"Saved {path}")


def main():
    args = parse_args()
    avail = mem_available_mb()
    if avail < 2000:
        print(f"Warning: only {avail} MB RAM available; the GPU shares it, so body tracking may run out of memory.")
    zed = open_camera(args)
    start_body_tracking(zed, args)
    info = zed.get_camera_information()
    cam_w = info.camera_configuration.resolution.width
    h_fov = float(info.camera_configuration.calibration_parameters.left_cam.h_fov)
    scale = IMG_W / cam_w
    bones = FORMATS[args.format][1]
    panel_res = sl.Resolution(IMG_W, IMG_H)

    image, bodies = sl.Mat(), sl.Bodies()
    runtime = sl.RuntimeParameters()
    runtime.measure3D_reference_frame = sl.REFERENCE_FRAME.CAMERA
    body_runtime = sl.BodyTrackingRuntimeParameters()
    body_runtime.detection_confidence_threshold = args.confidence
    state = {"paused": False}
    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)

    loop_ms = deque(maxlen=30)
    composite, failures = None, 0
    start = last_print = time.perf_counter()
    print(f"Body tracking: {args.model} model, BODY_{args.format}, {args.depth_mode} depth, {avail} MB RAM free at start")

    try:
        while True:
            t0 = time.perf_counter()
            if zed.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                failures += 1
                if failures > 30:
                    raise SystemExit("Camera stopped delivering frames.")
                continue
            failures = 0

            if not state["paused"] or composite is None:
                zed.retrieve_image(image, sl.VIEW.LEFT, sl.MEM.CPU, panel_res)
                zed.retrieve_bodies(bodies, body_runtime)
                people = [to_person(b) for b in bodies.body_list if b.tracking_state == sl.OBJECT_TRACKING_STATE.OK]
                fps = 1000 / (sum(loop_ms) / len(loop_ms)) if loop_ms else 0.0
                frame = np.ascontiguousarray(cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR))
                composite = compose(frame, people, bones, scale, h_fov, f"BODY_{args.format} {args.model}  {len(people)} people  {fps:4.1f} fps")

                now = time.perf_counter()
                if args.headless and now - last_print >= 1.0:
                    last_print = now
                    print(f"{fps:5.1f} fps | {len(people)} people")
                    for p in people:
                        pos = "--" if not p.located else f"right {p.position[0]:+.2f} up {-p.position[1]:+.2f} fwd {p.position[2]:.2f} m"
                        print(f"   ID {p.id:3d}  dist {p.distance:.2f} m  {pos}  speed {p.speed:.2f} m/s  conf {p.confidence:.0f}")

            if not args.headless:
                cv2.imshow(WINDOW, composite)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord(" "):
                    state["paused"] = not state["paused"]
                elif key == ord("s"):
                    save_snapshot(composite)

            loop_ms.append((time.perf_counter() - t0) * 1000)
            if args.duration and time.perf_counter() - start >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if args.save_last and composite is not None:
            cv2.imwrite(str(args.save_last), composite)
        zed.disable_body_tracking()
        zed.disable_positional_tracking()
        zed.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
