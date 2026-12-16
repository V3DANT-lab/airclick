#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AirClick Pics
=============
A webcam photo booth that ONLY takes a picture when you STICK YOUR TONGUE OUT.

How it works
------------
1. Opens your webcam and runs MediaPipe Face Mesh every frame (processed on a
   downscaled copy for speed, drawn on the full-size view for quality).
2. Measures the vertical distance between the upper inner-lip landmark (13)
   and the lower inner-lip landmark (14). When that mouth opening exceeds
   TONGUE_THRESHOLD (a heuristic for "mouth open / tongue out"), a photo is
   captured. Landmark positions AND the ratio are exponentially smoothed so
   the dots stay calm and the trigger never flickers.
3. The ORIGINAL captured frame is saved to the SAME folder as this script as
       airclick_YYYYMMDD_HHMMSS.jpg
4. The captured image is auto-cleaned with cv2.detailEnhance + a light
   unsharp mask, and shown as a Picture-in-Picture (PIP) thumbnail in the
   BOTTOM-RIGHT corner of the live window. The PIP fades in, holds for
   PIP_SECONDS, fades out, and shows a shrinking green time bar. A short
   white shutter flash plays on every capture.
5. While live, the lips are highlighted with dots:
       BLUE dots   = mouth / outer lip landmarks
       YELLOW dots = inner mouth / lower lip landmarks used for detection
   A "mouth-open meter" bar on the left shows how close you are to firing.
6. Every capture SPEAKS "You're captured!" in a male voice (ElevenLabs,
   pre-made voice "George"). The phrase is generated once at startup and
   cached next to the script, so captures play instantly. If no key or no
   network is available it falls back to an offline male voice and finally
   a chime. The preview opens in a large 1600x900 window (press f for
   fullscreen, drag edges to resize).

Capture etiquette (anti-spam)
-----------------------------
A shot fires only when ALL of these hold:
  * smoothed mouth-open ratio above TONGUE_THRESHOLD for CONFIRM_FRAMES frames
  * at least COOLDOWN_SECONDS since the last shot (hard floor)
  * since the last shot you CLOSED your mouth once again
    (REQUIRE_MOUTH_CLOSE = True). So holding your tongue out takes ONE photo,
    not a burst. Set REQUIRE_MOUTH_CLOSE = False to allow a photo every
    cooldown instead.

How to run
----------
    # 1) create and activate a virtual environment
    python3 -m venv .venv
    source .venv/bin/activate          # Windows: .venv\\Scripts\\activate

    # 2) install dependencies
    pip install -r requirements.txt

    # 3) run
    python airclick_pics.py
    python airclick_pics.py --list-cameras          # find your camera index
    python airclick_pics.py --camera 1 --threshold 0.04
    python airclick_pics.py --help                  # all options

Keys (in the video window)
--------------------------
    q / ESC : quit
    c       : capture right now (manual fallback - always works)
    m       : toggle mirror view
    o       : open the folder where photos are saved
    f       : toggle fullscreen
    + / -   : raise / lower TONGUE_THRESHOLD live (also = _ and ] [)

Voice ("You're captured!")
--------------------------
* Male ElevenLabs voice (George). Generated ONCE at startup and cached as
  voice_youre_captured.wav/.mp3 next to the script - zero latency on
  capture, no repeated API calls.
* API key loading order: ELEVENLABS_API_KEY env var, then a .env file next
  to the script / any folder above it / ~/.env (created by
  `npx -y @elevenlabs/cli@latest onboard init`). The key is never printed
  or hard-coded.
* No key or offline? It speaks via espeak (male voice), Windows SAPI, or
  finally a chime. `--no-voice` disables speaking entirely.
* Want a different male voice? Edit ELEVEN_VOICE_ID in voice_capture.py -
  alternatives are listed there (Daniel, Charlie, Roger).

TONGUE_THRESHOLD tuning (short version, full notes at bottom of file)
--------------------------------------------------------------------
The HUD shows the live smoothed "mouth-open ratio". Watch this number with
your mouth closed, then with your tongue out, and set the threshold between:
    * captures while you just talk or smile   -> RAISE the threshold
    * tongue out but nothing happens          -> LOWER the threshold
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

import voice_capture as voice

# =============================================================================
# TUNABLE SETTINGS  (safe to edit by hand - or tune live with the +/- keys)
# =============================================================================
# TONGUE_THRESHOLD - the heart of the trigger.
#
#   mouth_open_ratio = vertical gap between lip landmarks 13 and 14
#                      ---------------------------------------------
#                      face width (landmarks 234 -> 454)
#
#   Because the gap is NORMALISED by face width, this value does not change
#   when you move closer to / further from the camera.
#
#   Typical values:  closed mouth ~ 0.010 - 0.030
#                    slightly open ~ 0.040 - 0.060
#                    wide open / tongue out ~ 0.080 - 0.250
#
#   If it captures while you are only talking  -> RAISE it (try 0.07 - 0.10)
#   If it never captures, tongue out or not    -> LOWER it (try 0.035 - 0.05)
#   You can also tune it live in the app with the  + / -  keys; the HUD prints
#   the current ratio so you can pick a value just above your "closed" value.
TONGUE_THRESHOLD = 0.055

COOLDOWN_SECONDS = 2.0      # minimum time between captures (hard floor)
CONFIRM_FRAMES = 2          # smoothed ratio must exceed the threshold this
                            # many frames in a row before capturing.
REQUIRE_MOUTH_CLOSE = True  # True: after a shot you must close your mouth
                            # once before another shot can arm (no burst
                            # while holding the tongue out). False: a photo
                            # every COOLDOWN_SECONDS while it stays open.
REARM_FACTOR = 0.7          # considered "closed" when ratio < factor*threshold
REARM_FRAMES = 2            # ...for this many consecutive frames

# --- smoothness tuning -------------------------------------------------------
PROCESS_WIDTH = 640         # FaceMesh runs on a downscaled copy of this width
                            # (aspect kept). 640 is 2-3x faster than 720p and
                            # plenty accurate for lips. Raise if the camera
                            # sees you from very far away.
SMOOTH_ALPHA = 0.40         # landmark position smoothing (0=sluggish, 1=none).
                            # Lower = steadier dots but slower to follow.
RATIO_SMOOTH_ALPHA = 0.50   # mouth-open ratio smoothing (lower = calmer HUD
                            # and trigger; higher = more immediate).

# --- capture / PIP tuning ----------------------------------------------------
PIP_SECONDS = 5.0           # how long the cleaned thumbnail stays on screen
PIP_WIDTH = 260             # PIP thumbnail width in pixels
PIP_MARGIN = 20             # gap between PIP and the window edges (pixels)
PIP_FADE_IN = 0.25          # seconds for the PIP to fade in
PIP_FADE_OUT = 0.40         # seconds for the PIP to fade out
FLASH_PEAK = 0.70           # peak brightness of the shutter flash (0..1)
FLASH_DECAY = 0.72          # flash fade speed (multiplied every frame)

ENHANCE_SIGMA_S = 60        # cv2.detailEnhance: how much flat areas smooth out
ENHANCE_SIGMA_R = 0.45      # cv2.detailEnhance: how strongly edges are preserved

CAM_INDEX = 0               # default camera (--camera overrides)
FRAME_WIDTH = 1280          # requested camera resolution (--width overrides)
FRAME_HEIGHT = 720          # (--height overrides)
MIRROR_VIEW = True          # selfie-style mirrored preview (m key toggles)

WINDOW_WIDTH = 1600         # large preview window ('f' toggles fullscreen,
WINDOW_HEIGHT = 900         # drag the edges to resize freely)

# Files are saved next to THIS script, not next to the terminal you launched.
SAVE_DIR = Path(__file__).resolve().parent

# =============================================================================
# MEDIAPIPE FACE MESH LANDMARK GROUPS
# (standard FaceMesh indices - 468 landmarks)
# =============================================================================
# Outer lip ring  -> drawn BLUE
OUTER_LIP_IDX = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    409, 270, 269, 267, 0, 37, 39, 40, 185,
)
# Inner mouth / lower-lip ring -> drawn YELLOW
INNER_LIP_IDX = (
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
    415, 310, 311, 312, 13, 82, 81, 80, 191,
)
UPPER_INNER_LIP = 13        # trigger landmarks: vertical gap between these
LOWER_INNER_LIP = 14        # two points = the "mouth opening" measurement
FACE_LEFT_IDX = 234         # face-width reference points (scale normalisation)
FACE_RIGHT_IDX = 454

# BGR colours for the UI
BLUE = (255, 0, 0)
YELLOW = (0, 255, 255)
GREEN = (80, 220, 80)
ORANGE = (0, 165, 255)
RED = (60, 60, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


# =============================================================================
# SMALL UI HELPERS
# =============================================================================
def outline_text(img, text, org, scale, color, thickness=2):
    """Draw text with a black outline so it is readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def window_alive(title) -> bool:
    """True while the preview window still exists (user closed it via the X)."""
    try:
        return cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1
    except Exception:
        return True  # can't tell on this backend - assume it is alive


def open_camera(index: int, width: int, height: int):
    """Try to open `index`; returns an opened VideoCapture or None."""
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def open_folder(path: Path) -> None:
    """Open `path` in the OS file manager (best effort, never crashes)."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
        print(f"  opening folder: {path}")
    except Exception as exc:  # no file manager / headless machine
        print(f"  could not open folder ({exc})")


# =============================================================================
# DETECTION LOGIC (with smoothing)
# =============================================================================
def landmarks_to_points(landmarks, frame_w, frame_h) -> np.ndarray:
    """MediaPipe normalised landmarks -> (468, 2) float pixel array."""
    pts = np.empty((len(landmarks), 2), dtype=np.float32)
    for i, lm in enumerate(landmarks):
        pts[i, 0] = lm.x * frame_w
        pts[i, 1] = lm.y * frame_h
    return pts


def smooth_points(raw: np.ndarray, prev) -> np.ndarray:
    """One-pole (exponential) smoothing: kills landmark jitter, keeps
    responsiveness. First sighting snaps straight to the raw positions."""
    if prev is None:
        return raw.copy()
    return SMOOTH_ALPHA * raw + (1.0 - SMOOTH_ALPHA) * prev


def mouth_open_ratio(pts: np.ndarray) -> float:
    """
    Mouth-opening heuristic.

    Returns the vertical distance between the upper inner lip (landmark 13)
    and the lower inner lip (landmark 14), divided by the distance between
    the two face-side landmarks 234 and 454 ("face width").

    Normalising by face width makes the ratio independent of how close you
    sit to the camera. A bigger ratio == a wider open mouth == tongues out!
    """
    gap = abs(float(pts[LOWER_INNER_LIP, 1] - pts[UPPER_INNER_LIP, 1]))
    face_w = abs(float(pts[FACE_RIGHT_IDX, 0] - pts[FACE_LEFT_IDX, 0]))
    if face_w < 1e-3:
        return 0.0
    return gap / face_w


def draw_lip_dots(frame, pts: np.ndarray):
    """
    Visual feedback:
      * BLUE dots   on every outer-lip landmark
      * YELLOW dots on every inner-mouth / lower-lip landmark
      * the two trigger points (13 upper, 14 lower) get bigger YELLOW dots
        plus a thin yellow measuring line between them.
    """
    for i in OUTER_LIP_IDX:
        cv2.circle(frame, (int(pts[i, 0]), int(pts[i, 1])), 2, BLUE, -1,
                   cv2.LINE_AA)
    for i in INNER_LIP_IDX:
        cv2.circle(frame, (int(pts[i, 0]), int(pts[i, 1])), 2, YELLOW, -1,
                   cv2.LINE_AA)
    for i in (UPPER_INNER_LIP, LOWER_INNER_LIP):
        x, y = int(pts[i, 0]), int(pts[i, 1])
        cv2.circle(frame, (x, y), 5, YELLOW, 1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 3, YELLOW, -1, cv2.LINE_AA)
    p13 = (int(pts[UPPER_INNER_LIP, 0]), int(pts[UPPER_INNER_LIP, 1]))
    p14 = (int(pts[LOWER_INNER_LIP, 0]), int(pts[LOWER_INNER_LIP, 1]))
    cv2.line(frame, p13, p14, YELLOW, 1, cv2.LINE_AA)


# =============================================================================
# CAPTURE: AUTO-CLEAN + PIP OVERLAY
# =============================================================================
def enhance_photo(image: np.ndarray) -> np.ndarray:
    """
    Auto-clean a captured frame so it looks crisp and polished.

    1) cv2.detailEnhance  - edge-aware smoothing that keeps detail crisp
                            (falls back to a bilateral filter if unavailable).
    2) light unsharp mask - one extra touch of sharpening on top.
    """
    detail = getattr(cv2, "detailEnhance", None)
    if detail is not None:
        cleaned = detail(image, sigma_s=ENHANCE_SIGMA_S, sigma_r=ENHANCE_SIGMA_R)
    else:  # very old OpenCV build - approximate the same look
        cleaned = cv2.bilateralFilter(image, 9, 60, 9)

    blurred = cv2.GaussianBlur(cleaned, (0, 0), sigmaX=2.0)
    cleaned = cv2.addWeighted(cleaned, 1.35, blurred, -0.35, 0)  # unsharp mask
    return cleaned


def make_pip_canvas(cleaned_photo: np.ndarray, max_pip_h=None) -> np.ndarray:
    """
    Build the Picture-in-Picture thumbnail ONCE per capture (resize + border +
    'SAVED' badge), so the per-frame overlay is a cheap NumPy slice copy.
    """
    if max_pip_h is None:
        max_pip_h = FRAME_HEIGHT * 0.45
    ph, pw = cleaned_photo.shape[:2]
    pip_w = min(PIP_WIDTH, pw)
    pip_h = int(round(ph * pip_w / pw))
    # Never let the PIP take over more than ~45% of the window height.
    if pip_h > max_pip_h:
        pip_h = int(max_pip_h)
        pip_w = int(round(pw * pip_h / ph))
    pip = cv2.resize(cleaned_photo, (pip_w, pip_h), interpolation=cv2.INTER_AREA)

    # White border + a small "SAVED" badge.
    canvas = cv2.copyMakeBorder(pip, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=WHITE)
    cv2.rectangle(canvas, (3, 3), (81, 27), GREEN, -1)
    cv2.putText(canvas, "SAVED", (9, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                BLACK, 1, cv2.LINE_AA)
    return canvas


def overlay_pip(frame: np.ndarray, pip_canvas: np.ndarray, alpha: float = 1.0):
    """
    Paste the PIP thumbnail into the BOTTOM-RIGHT corner of the live frame.

    At alpha == 1 it is a plain NumPy slice assignment (cheap). While fading,
    the ROI is alpha-blended so the thumbnail appears and disappears smoothly.
    Returns the pasted rectangle (x1, y1, x2, y2) or None when skipped.
    """
    fh, fw = frame.shape[:2]
    ph, pw = pip_canvas.shape[:2]
    x2 = fw - PIP_MARGIN              # right edge of the PIP
    y2 = fh - PIP_MARGIN              # bottom edge of the PIP
    x1 = x2 - pw
    y1 = y2 - ph
    if x1 < 0 or y1 < 0:
        return None                   # window too small for the PIP - skip
    if alpha >= 0.999:
        # NumPy slice assignment: the actual "paste" happens on this one line.
        frame[y1:y2, x1:x2] = pip_canvas
    else:
        roi = frame[y1:y2, x1:x2]
        frame[y1:y2, x1:x2] = cv2.addWeighted(roi, 1.0 - alpha, pip_canvas,
                                              alpha, 0.0)
    return (x1, y1, x2, y2)


def pip_alpha(elapsed: float) -> float:
    """Fade-in / hold / fade-out envelope for the PIP thumbnail."""
    life = PIP_SECONDS
    if elapsed <= PIP_FADE_IN:
        return max(0.0, elapsed / PIP_FADE_IN)
    if elapsed >= life - PIP_FADE_OUT:
        return max(0.0, (life - elapsed) / PIP_FADE_OUT)
    return 1.0


def draw_flash(frame, amount: float, white_img) -> None:
    """Brief white shutter flash over the whole frame (amount 0..1)."""
    if amount <= 0.02:
        return
    frame[:] = cv2.addWeighted(frame, 1.0 - amount, white_img, amount, 0.0)


def draw_activation_meter(frame, ratio: float, threshold: float) -> None:
    """Left-side bar showing how close the mouth-open ratio is to firing."""
    h = frame.shape[0]
    bar_w = int(min(240, frame.shape[1] * 0.22))
    bar_h = 8
    x0, y0 = 10, h - 40
    fill = max(0.0, min(1.0, ratio / max(threshold, 1e-6)))
    color = GREEN if fill >= 1.0 else ORANGE
    cv2.rectangle(frame, (x0 - 1, y0 - 1), (x0 + bar_w + 1, y0 + bar_h + 1),
                  WHITE, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (x0, y0), (x0 + int(bar_w * fill), y0 + bar_h),
                  color, -1)
    outline_text(frame, "mouth open", (x0, y0 - 8), 0.42, WHITE)


def draw_hud(frame, status, status_color, ratio, threshold,
             cooldown_left, fps):
    """Top-left status panel showing detection state + tuning numbers."""
    cv2.rectangle(frame, (0, 0), (390, 110), BLACK, -1)
    outline_text(frame, "AirClick Pics", (10, 26), 0.7, WHITE)
    outline_text(frame, status, (10, 54), 0.6, status_color)
    outline_text(
        frame,
        f"mouth-open: {ratio:5.3f}  threshold: {threshold:5.3f}",
        (10, 78), 0.5, YELLOW,
    )
    extra = []
    if cooldown_left > 0:
        extra.append(f"cooldown {cooldown_left:0.1f}s")
    if fps > 0:
        extra.append(f"{fps:0.0f} fps")
    if extra:
        outline_text(frame, "  |  ".join(extra), (10, 100), 0.48, WHITE)
    outline_text(
        frame,
        "q=quit c=now m=mirror o=folder f=full +/-=threshold",
        (10, frame.shape[0] - 14), 0.48, WHITE,
    )


# =============================================================================
# MAIN LOOP
# =============================================================================
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="airclick_pics",
        description="Webcam photo booth: sticks YOUR tongue out = cheese!",
    )
    parser.add_argument("--camera", type=int, default=None,
                        help="camera index (default: 0)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="TONGUE_THRESHOLD, e.g. 0.055 (default)")
    parser.add_argument("--width", type=int, default=None,
                        help="camera capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=None,
                        help="camera capture height (default: 720)")
    parser.add_argument("--save-dir", default=None,
                        help="where to save photos (default: script folder)")
    parser.add_argument("--list-cameras", action="store_true",
                        help="probe camera indices 0-5 and exit")
    parser.add_argument("--fullscreen", action="store_true",
                        help="start the preview window in fullscreen")
    parser.add_argument("--no-voice", action="store_true",
                        help="disable the 'You're captured!' voice")
    args = parser.parse_args(argv)

    if args.list_cameras:
        print("Probing camera indices 0-5 ...")
        found = False
        for i in range(6):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                print(f"  camera {i}: AVAILABLE")
                found = True
            cap.release()
        if not found:
            print("  none found - check plugs/permissions")
        return

    save_dir = Path(args.save_dir).resolve() if args.save_dir else SAVE_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    threshold = args.threshold if args.threshold is not None else TONGUE_THRESHOLD
    cam_index = CAM_INDEX if args.camera is None else args.camera
    req_w = FRAME_WIDTH if args.width is None else args.width
    req_h = FRAME_HEIGHT if args.height is None else args.height

    print("=" * 62)
    print("AirClick Pics  -  tongue out = cheese!")
    print(f"Photos will be saved in:  {save_dir}")
    print("Keys:  q/ESC quit | c snap now | m mirror | o folder | f full | +/-")
    print("=" * 62)

    # Voice: prepares "You're captured!" in a background thread at startup,
    # then speaks it on every capture (voice_capture.py, ElevenLabs).
    voice.startup(save_dir, enabled=not args.no_voice)

    camera = open_camera(cam_index, req_w, req_h)
    if camera is None:
        print(
            "\nERROR: could not open the webcam.\n"
            "Troubleshooting:\n"
            "  * Close Zoom/Meet/other apps that may be using the camera.\n"
            "  * Run  python airclick_pics.py --list-cameras  to find its index.\n"
            "  * Linux: make sure your user is in the 'video' group.\n"
        )
        sys.exit(1)

    window_title = "AirClick Pics - stick out your tongue!"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    # Large preview (still resizable by dragging; 'f' toggles fullscreen).
    cv2.resizeWindow(window_title, WINDOW_WIDTH, WINDOW_HEIGHT)
    fullscreen = bool(args.fullscreen)
    if fullscreen:
        cv2.setWindowProperty(window_title, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN)

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,        # live stream -> tracking is faster
        max_num_faces=1,                # only need one face
        refine_landmarks=False,         # lips only; iris refinement not needed
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # --- capture / trigger state ---------------------------------------------
    consecutive_hits = 0        # frames above threshold (debounce)
    below_hits = 0              # frames clearly closed (re-arm counter)
    rearmed = True              # allowed to fire? (REQUIRE_MOUTH_CLOSE)
    last_capture_time = -1e9    # so the very first trigger can fire instantly
    mirror = MIRROR_VIEW

    smooth_pts = None           # smoothed landmark pixels (None = no face yet)
    missed_faces = 0            # consecutive frames without a face
    ratio_s = 0.0               # smoothed mouth-open ratio for HUD/trigger

    # --- PIP / flash state -----------------------------------------------------
    pip_canvas = None           # cleaned PIP thumbnail (None = not showing)
    pip_started = 0.0           # wall-clock time the PIP appeared
    flash_amount = 0.0          # white shutter flash level (0..1)
    last_save_path = None

    fps = 0.0
    prev_tick = cv2.getTickCount()
    bad_streak = 0              # consecutive failed reads (drop tolerance)
    reopen_tries = 0            # camera reconnect attempts used

    def do_capture(frame) -> None:
        """Shared by the tongue trigger and the manual 'c' key."""
        nonlocal pip_canvas, pip_started, flash_amount, last_save_path
        nonlocal rearmed, consecutive_hits, last_capture_time
        last_capture_time = time.time()
        consecutive_hits = 0
        rearmed = False                      # must close mouth to re-arm

        stamp = datetime.now().strftime("airclick_%Y%m%d_%H%M%S")
        save_path = save_dir / f"{stamp}.jpg"
        suffix = 0
        while save_path.exists():            # never overwrite an earlier shot
            suffix += 1
            save_path = save_dir / f"{stamp}_{suffix}.jpg"
        last_save_path = save_path
        # Save the ORIGINAL frame (pre-enhancement), in the view you see.
        ok = cv2.imwrite(str(last_save_path), frame,
                         [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        print(f"  {'CAPTURED' if ok else 'ERROR: save failed'}"
              f" -> {last_save_path}")

        # -------- AUTO-CLEAN + PIP: clean, thumbnail, keep for PIP_SECONDS --
        cleaned = enhance_photo(frame)
        pip_canvas = make_pip_canvas(cleaned, max_pip_h=0.45 * frame.shape[0])
        pip_started = last_capture_time
        flash_amount = 1.0                   # shutter flash starts
        voice.play_capture()                 # "You're captured!" (non-blocking)

    try:
        while True:
            # -------------------------------------------------- read frame --
            ok, frame = camera.read()
            if not ok or frame is None:
                # Cheap webcams occasionally drop a frame: tolerate a short
                # streak, but reconnect (or give up politely) if it persists.
                bad_streak += 1
                if bad_streak == 5:
                    print("  camera hiccup - retrying ...")
                if bad_streak >= 30:
                    if reopen_tries >= 3:
                        print("  camera keeps failing - closing. Bye!")
                        break
                    reopen_tries += 1
                    print(f"  reopening camera (attempt {reopen_tries}/3) ...")
                    camera.release()
                    time.sleep(0.5)
                    camera = open_camera(cam_index, req_w, req_h)
                    if camera is None:
                        time.sleep(1.0)
                    else:
                        bad_streak = 0
                continue

            if mirror:
                frame = cv2.flip(frame, 1)   # mirror view feels natural
            fh, fw = frame.shape[:2]
            bad_streak = 0                   # a good read clears failure streak
            now = time.time()

            # ------------------------- Face Mesh on a SPEED-OPTIMISED COPY --
            # FaceMesh output is normalised (0..1), so running it on a smaller
            # same-aspect copy costs nothing in accuracy on the full frame.
            process_w = min(PROCESS_WIDTH, fw)
            process_h = int(round(fh * process_w / fw))
            small = frame if process_w >= fw else cv2.resize(
                frame, (process_w, process_h), interpolation=cv2.INTER_AREA)
            results = face_mesh.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

            face_found = bool(results.multi_face_landmarks)
            cooldown_left = COOLDOWN_SECONDS - (now - last_capture_time)
            if face_found:
                missed_faces = 0
                raw_pts = landmarks_to_points(
                    results.multi_face_landmarks[0].landmark, fw, fh)
                smooth_pts = smooth_points(raw_pts, smooth_pts)
                draw_lip_dots(frame, smooth_pts)
                raw_ratio = mouth_open_ratio(smooth_pts)
                ratio_s = (raw_ratio if ratio_s == 0.0
                           else RATIO_SMOOTH_ALPHA * raw_ratio
                           + (1.0 - RATIO_SMOOTH_ALPHA) * ratio_s)

                if ratio_s > threshold:
                    consecutive_hits += 1
                else:
                    consecutive_hits = 0

                # ------------------------------------ re-arm (mouth closed) --
                if rearmed is False and REQUIRE_MOUTH_CLOSE:
                    if ratio_s < threshold * REARM_FACTOR:
                        below_hits += 1
                        if below_hits >= REARM_FRAMES:
                            rearmed = True
                            below_hits = 0
                    else:
                        below_hits = 0

                # --------------------------- THE CAPTURE TRIGGER ------------
                # Fire only when the smoothed opening has been above the
                # threshold for CONFIRM_FRAMES frames, the cooldown has
                # elapsed, and (optionally) the mouth was closed since the
                # last shot - so holding a tongue out is ONE photo, no burst.
                time_ok = cooldown_left <= 0.0
                mouth_ok = (rearmed if REQUIRE_MOUTH_CLOSE else True)
                if time_ok and mouth_ok and consecutive_hits >= CONFIRM_FRAMES:
                    do_capture(frame)
            else:
                missed_faces += 1
                if missed_faces > 8:
                    smooth_pts = None        # stale - snap on next sighting
                if missed_faces == 1:
                    consecutive_hits = 0
                    ratio_s = 0.0

            # ------------------------------------------------------------ PIP
            # While the PIP is alive, fade-paste it into the bottom-right.
            if pip_canvas is not None:
                elapsed = now - pip_started
                if elapsed < PIP_SECONDS:
                    rect = overlay_pip(frame, pip_canvas, pip_alpha(elapsed))
                    if rect is not None:
                        # shrinking green bar = time left before the pop fades
                        x1, y1, x2, _y2 = rect
                        remain = 1.0 - elapsed / PIP_SECONDS
                        cv2.rectangle(frame, (x1, y1),
                                      (x1 + int((x2 - x1) * remain), y1 + 4),
                                      GREEN, -1)
                else:
                    pip_canvas = None       # a few seconds passed - remove it

            # ---------------------------------------------- shutter flash ----
            if flash_amount > 0.02:
                draw_flash(frame, flash_amount * FLASH_PEAK,
                           np.full_like(frame, 255))
                flash_amount *= FLASH_DECAY
            else:
                flash_amount = 0.0

            # --------------------------------------------------------- HUD --
            if not face_found:
                status, color = ("NO FACE FOUND", RED)
            elif last_save_path is not None and now - pip_started < PIP_SECONDS:
                status, color = (f"CAPTURED! {last_save_path.name}", GREEN)
            elif ratio_s > threshold:
                status, color = ("READY - stick your tongue out!", YELLOW)
            else:
                status, color = ("scanning for tongue ...", ORANGE)
            draw_hud(frame, status, color, ratio_s, threshold,
                     max(0.0, cooldown_left), fps)
            draw_activation_meter(frame, ratio_s, threshold)

            # FPS estimate (smoothed), purely informational.
            tick = cv2.getTickCount()
            instant_fps = cv2.getTickFrequency() / max(1, tick - prev_tick)
            fps = instant_fps if fps == 0 else 0.9 * fps + 0.1 * instant_fps
            prev_tick = tick

            cv2.imshow(window_title, frame)
            if not window_alive(window_title):
                break                        # user clicked the X button
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):        # q or ESC -> quit
                break
            elif key == ord("c"):            # manual capture, always works
                do_capture(frame)
            elif key == ord("m"):            # toggle mirror view
                mirror = not mirror
                smooth_pts = None            # layout jumps -> resnap dots
                print(f"  mirror view: {'ON' if mirror else 'OFF'}")
            elif key == ord("o"):            # open the saved-photos folder
                open_folder(last_save_path.parent if last_save_path
                            else save_dir)
            elif key == ord("f"):            # toggle fullscreen preview
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    window_title, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                print(f"  fullscreen: {'ON' if fullscreen else 'OFF'}")
            elif key in (ord("+"), ord("="), ord("]")):
                threshold = min(0.20, threshold + 0.005)
                print(f"  TONGUE_THRESHOLD -> {threshold:.3f}")
            elif key in (ord("-"), ord("_"), ord("[")):
                threshold = max(0.020, threshold - 0.005)
                print(f"  TONGUE_THRESHOLD -> {threshold:.3f}")
            elif key != 255:                 # any other key -> show mapping
                print(f"  (key {key}: q=quit c=snap m=mirror o=folder +/-=tune)")
    except KeyboardInterrupt:
        print("\nInterrupted - shutting down.")
    finally:
        face_mesh.close()
        camera.release()
        cv2.destroyAllWindows()
        print("AirClick Pics closed. Bye!")


if __name__ == "__main__":
    main()
