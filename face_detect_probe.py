"""
face_detect_probe.py -- why does the face landmarker miss the face in whole recordings (117xxxx / 118xxxx)?

For each video, samples --n frames spread over the video and runs MediaPipe FaceLandmarker (IMAGE mode, the
settings of extract_face_keypoints.py) on four versions of each frame:
  full        the frame as it is (what extraction did)
  full_x2     the frame upscaled 2x
  top_x2      the top half of the frame, upscaled 2x
  center_x3   the central top region (middle 50% width, top 50% height), upscaled 3x
Prints the detection rate per version and the frame size, and saves one sample frame per video
(<out>/<video>.jpg) so you can look at the framing. If a crop or upscale fixes the misses, re-extracting the
face on that crop would recover the face stream for those recordings.

    python face_detect_probe.py --videos 1179224_A 1176566_B 1204877_A 1249741_B 1413485_A 1244978_B
"""
import argparse
import os

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

CAM = {"A": "1a1", "B": "1b1"}


def versions(frame):
    h, w = frame.shape[:2]
    up = lambda x, k: cv2.resize(x, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    return {"full": frame, "full_x2": up(frame, 2), "top_x2": up(frame[: h // 2], 2),
            "center_x3": up(frame[: h // 2, w // 4: 3 * w // 4], 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--video-dir", default="raw_data/videos")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--model", default="face_landmarker.task")
    ap.add_argument("--out", default="evaluation_phrase/face_probe")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    opt = mp_vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=args.model),
                                          running_mode=mp_vision.RunningMode.IMAGE, num_faces=1,
                                          min_face_detection_confidence=0.5, min_face_presence_confidence=0.5)
    with mp_vision.FaceLandmarker.create_from_options(opt) as fl:
        print(f"{'video':<16s} {'size':>9s} " + " ".join(f"{k:>9s}" for k in ("full", "full_x2", "top_x2", "center_x3")))
        for v in args.videos:
            d, p = v.rsplit("_", 1)
            path = os.path.join(args.video_dir, f"{d}_{CAM[p]}.mp4")
            cap = cv2.VideoCapture(path)
            T = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if T <= 0:
                print(f"{v}: cannot open {path}")
                continue
            hits, size = {}, ""
            for j, t in enumerate(np.linspace(0, T - 1, args.n).astype(int)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
                ok, frame = cap.read()
                if not ok:
                    continue
                size = f"{frame.shape[1]}x{frame.shape[0]}"
                if j == args.n // 2:
                    cv2.imwrite(os.path.join(args.out, f"{v}.jpg"), frame)
                for k, img in versions(frame).items():
                    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    r = fl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    hits.setdefault(k, []).append(bool(r.face_landmarks))
            cap.release()
            print(f"{v:<16s} {size:>9s} " + " ".join(f"{100 * np.mean(hits[k]):8.0f}%" for k in hits))
    print(f"\nsample frames in {args.out}/")


if __name__ == "__main__":
    main()