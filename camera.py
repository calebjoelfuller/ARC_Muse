"""
Optional webcam support for ARC.

The camera is deliberately not a core dependency. Snapshot capture
uses ffmpeg/V4L2 when available, then OpenCV if installed. That lets
an old USB webcam prove itself on Witcher without forcing a heavy
vision stack into the normal ARC_Muse install.

Future vision work should build on this seam: presence/motion checks,
tray-slot occupancy, coloured-marker/object finding, and eventually
visual alignment. None of that should bypass Robot's joint limits or
the safety supervisor.
"""

import glob
import shutil
import subprocess
from datetime import datetime
from pathlib import Path


def list_cameras():
    """Return V4L2 device paths visible to Linux."""
    return sorted(glob.glob("/dev/video*"))


def _photo_path(config, now=None):
    camera = config.get("camera", {}) or {}
    output_dir = Path(camera.get("output_dir", "photos"))
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return output_dir / f"arc-{stamp}.jpg"


def capture_photo(config, now=None):
    """Capture one webcam still and return its Path.

    Raises RuntimeError with a practical message if no camera backend
    is available or capture fails.
    """
    camera = config.get("camera", {}) or {}
    if camera.get("enabled") is False:
        raise RuntimeError("Camera is disabled in config.json.")
    device = str(camera.get("device", "/dev/video0"))
    width = int(camera.get("width", 640))
    height = int(camera.get("height", 480))
    path = _photo_path(config, now=now)
    path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    errors = []
    if ffmpeg:
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-f", "v4l2",
            "-video_size", f"{width}x{height}",
            "-i", device,
            "-frames:v", "1",
            "-y", str(path),
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=15)
            if result.returncode == 0 and path.exists() \
                    and path.stat().st_size > 0:
                return path
            errors.append(
                (result.stderr or result.stdout or "ffmpeg failed").strip())
        except (OSError, subprocess.TimeoutExpired) as e:
            errors.append(str(e))

    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is not None:
        source = int(device) if device.isdigit() else device
        capture = cv2.VideoCapture(source)
        try:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            frame = None
            # Old webcams often need a few frames for exposure to settle.
            for _ in range(5):
                ok, candidate = capture.read()
                if ok and candidate is not None:
                    frame = candidate
            if frame is not None and cv2.imwrite(str(path), frame):
                return path
            errors.append("OpenCV could not read/write a frame")
        finally:
            capture.release()

    detail = f" Last error: {errors[-1]}" if errors else ""
    raise RuntimeError(
        f"Could not capture from webcam {device}. Check it is plugged "
        f"in, then install ffmpeg (sudo apt install ffmpeg) or OpenCV "
        f"(sudo apt install python3-opencv).{detail}")
