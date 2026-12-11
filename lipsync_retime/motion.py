"""Per-frame motion magnitude analysis (pure FFmpeg + stdlib Python, zero OpenCV)."""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from typing import List, Tuple

from .media import get_ffmpeg_exe


@dataclass
class MotionProfile:
    mean_mad: float
    max_mad: float
    mean_p95: float
    max_p95: float
    optical_flow_safe: bool

    def to_dict(self) -> dict:
        return asdict(self)


def compute_frame_motion(
    video_path: str,
    width: int = 96,
    height: int = 96,
) -> Tuple[List[float], List[float]]:
    """Compute per-frame (mean_mad, top5pct_peak_mad) normalized to [0, 1].

    Why top-5% localized pixel diff (`p95`)?
    In close-up shots (e.g. a hand rising into frame while the subject stays still),
    global mean MAD stays deceptively low, yet optical-flow interpolation (`minterpolate`)
    will smear fast-moving fingers. Tracking the mean of the top 5% most-changed pixels
    reliably catches localized fast motion so the planner avoids optical flow there.
    """
    ff = get_ffmpeg_exe()
    cmd = [
        ff,
        "-v", "error",
        "-i", video_path,
        "-vf", f"scale={width}:{height}:flags=area,format=gray",
        "-f", "rawvideo",
        "-pix_fmt", "gray",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    frame_bytes = width * height
    top_k = max(1, frame_bytes // 20)  # top 5% pixels
    mean_mads: List[float] = []
    peak_mads: List[float] = []
    prev: bytes | None = None

    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        if prev is None:
            mean_mads.append(0.0)
            peak_mads.append(0.0)
        else:
            # Build 256-bin histogram of absolute differences — super fast in pure Python!
            hist = [0] * 256
            total_diff = 0
            for a, b in zip(prev, buf):
                d = a - b if a >= b else b - a
                hist[d] += 1
                total_diff += d
            mean_mads.append(total_diff / (frame_bytes * 255.0))

            # Average of the top 5% largest diffs from the histogram (O(256)!)
            rem = top_k
            top_sum = 0
            for d in range(255, -1, -1):
                c = hist[d]
                if c <= 0:
                    continue
                if c >= rem:
                    top_sum += d * rem
                    break
                top_sum += d * c
                rem -= c
            peak_mads.append(top_sum / (top_k * 255.0))
        prev = buf

    proc.wait()
    return mean_mads, peak_mads


def evaluate_segment_motion(
    mean_mads: List[float],
    peak_mads: List[float],
    start_frame: int,
    end_frame: int,
    safe_peak_threshold: float = 0.085,
    safe_mean_threshold: float = 0.025,
) -> MotionProfile:
    """Summarize motion over internal transitions within [start_frame, end_frame).

    Skips `start_frame` itself since its diff compares against the previous shot's last frame.
    """
    i0 = min(len(mean_mads), start_frame + 1)
    i1 = min(len(mean_mads), end_frame)
    if i1 <= i0:
        return MotionProfile(0.0, 0.0, 0.0, 0.0, True)

    seg_m = mean_mads[i0:i1]
    seg_p = peak_mads[i0:i1]
    mean_mad = sum(seg_m) / len(seg_m)
    max_mad = max(seg_m)
    mean_p95 = sum(seg_p) / len(seg_p)
    max_p95 = max(seg_p)
    # Optical flow is safe when localized fast motion stays below threshold
    safe = (max_p95 < safe_peak_threshold) and (mean_mad < safe_mean_threshold)
    return MotionProfile(
        mean_mad=round(mean_mad, 5),
        max_mad=round(max_mad, 5),
        mean_p95=round(mean_p95, 5),
        max_p95=round(max_p95, 5),
        optical_flow_safe=safe,
    )
