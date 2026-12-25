"""Automated QA checker for Anti-Short rendered MP4s: ffprobe, 12-frame contact sheet, seam diff & loop test."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


def run_ffprobe(mp4: Path) -> dict:
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(mp4)],
        text=True,
    )
    return json.loads(out)


def check_video(mp4: Path) -> None:
    stem = mp4.stem
    out_dir = mp4.parent

    info = run_ffprobe(mp4)
    v_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    a_stream = next(s for s in info["streams"] if s["codec_type"] == "audio")
    w, h = int(v_stream["width"]), int(v_stream["height"])
    fps_s = v_stream["r_frame_rate"]
    v_dur = float(v_stream.get("duration", info["format"]["duration"]))
    a_dur = float(a_stream.get("duration", info["format"]["duration"]))
    nb_frames = int(v_stream.get("nb_frames", 0))

    print(f"=== QA REPORT: {mp4.name} ===")
    print(f"Resolution : {w}x{h} (expect 1080x1920)")
    print(f"FPS        : {fps_s} (expect 60/1) | Frames: {nb_frames}")
    print(f"Duration   : video={v_dur:.4f}s | audio={a_dur:.4f}s | diff={abs(v_dur - a_dur):.4f}s")
    print(f"Size       : {mp4.stat().st_size / 1e6:.2f} MB")

    cap = cv2.VideoCapture(str(mp4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0

    # 1. Extract 12 evenly distributed frames (4x3 contact sheet)
    idxs = np.linspace(0, max(0, total - 1), 12, dtype=int).tolist()
    tiles = []
    for i, fi in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, img = cap.read()
        if not ok:
            img = np.zeros((1920, 1080, 3), dtype=np.uint8)
        small = cv2.resize(img, (270, 480), interpolation=cv2.INTER_AREA)
        t_sec = fi / fps
        cv2.putText(small, f"#{fi} ({t_sec:.1f}s)", (10, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 220), 2, cv2.LINE_AA)
        tiles.append(small)

    rows = [np.hstack(tiles[r * 4:(r + 1) * 4]) for r in range(3)]
    sheet = np.vstack(rows)
    contact_path = out_dir / f"{stem}_contact_12.jpg"
    cv2.imwrite(str(contact_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Contact 12 : {contact_path}")

    # 2. Seam compare: last frame vs frame 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    _, f0 = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 1))
    _, flast = cap.read()
    cap.release()

    mad = float(np.mean(np.abs(f0.astype(np.float32) - flast.astype(np.float32))))
    print(f"Seam MAD   : {mad:.3f} / 255.0 (frame {total - 1} vs frame 0)")

    s_last = cv2.resize(flast, (360, 640), interpolation=cv2.INTER_AREA)
    s_first = cv2.resize(f0, (360, 640), interpolation=cv2.INTER_AREA)
    cv2.putText(s_last, f"LAST FRAME (#{total - 1})", (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 200, 80), 2, cv2.LINE_AA)
    cv2.putText(s_first, "FIRST FRAME (#0)", (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (100, 255, 180), 2, cv2.LINE_AA)
    seam_img = np.hstack([s_last, s_first])
    seam_path = out_dir / f"{stem}_seam_compare.jpg"
    cv2.imwrite(str(seam_path), seam_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Seam img   : {seam_path}")

    # 3. Create [last 2s] + [first 2s] loop test clip
    loop_path = out_dir / f"{stem}_loop_test.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        t_dir = Path(tmp)
        tail = t_dir / "tail.mp4"
        head = t_dir / "head.mp4"
        lst = t_dir / "concat.txt"
        subprocess.check_call([
            "ffmpeg", "-y", "-ss", f"{max(0.0, v_dur - 2.0):.3f}", "-i", str(mp4),
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-c:a", "aac", "-b:a", "192k", str(tail)
        ], stderr=subprocess.DEVNULL)
        subprocess.check_call([
            "ffmpeg", "-y", "-t", "2.0", "-i", str(mp4),
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-c:a", "aac", "-b:a", "192k", str(head)
        ], stderr=subprocess.DEVNULL)
        lst.write_text(f"file '{tail.as_posix()}'\nfile '{head.as_posix()}'\n", encoding="utf-8")
        subprocess.check_call([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
            "-c", "copy", str(loop_path)
        ], stderr=subprocess.DEVNULL)
    print(f"Loop test  : {loop_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python qa_check.py <video.mp4>")
        sys.exit(1)
    check_video(Path(sys.argv[1]))
