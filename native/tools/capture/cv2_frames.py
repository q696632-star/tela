"""The reference's guide frames: OpenCV through VideoHelperSuite's cv_frame_generator loop at force_rate 24, dumped as raw RGB24.

    python3 cv2_frames.py clip.mp4 out.rgb        (run with the ComfyUI venv: it has cv2)

tests/cpu/engine_media.cpp compares the engine's decode with these bytes (data: $H3_DATA/r3sound/<clip>-cv2.rgb).
"""
import sys

import cv2
import numpy as np


def cv_frames(path, force_rate=24.0):
    cap = cv2.VideoCapture(path)
    if not (cap.isOpened() and cap.grab()):
        raise SystemExit(f"{path} could not be loaded with cv2")
    base, step = 1 / cap.get(cv2.CAP_PROP_FPS), 1 / force_rate
    clock, frames = step, []
    while cap.isOpened():
        if clock < step:
            if not cap.grab():
                break
            clock += base
        if clock < step:
            continue
        clock -= step
        frames.append(cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB))
    return np.stack(frames)


if __name__ == "__main__":
    frames = cv_frames(sys.argv[1])
    frames.tofile(sys.argv[2])
    print(sys.argv[1], frames.shape)
