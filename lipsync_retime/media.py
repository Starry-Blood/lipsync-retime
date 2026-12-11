"""FFmpeg media probing, shot boundary detection, and audio extraction."""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import wave
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration: float
    pix_fmt: str
    colorspace: str
    has_audio: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AudioInfo:
    path: str
    duration: float
    sample_rate: int
    channels: int

    def to_dict(self) -> dict:
        return asdict(self)


def get_ffmpeg_exe() -> str:
    """Resolve FFmpeg binary from imageio-ffmpeg or system PATH."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except ImportError:
        pass
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    raise RuntimeError(
        "FFmpeg not found. Install imageio-ffmpeg (`pip install imageio-ffmpeg`) or add ffmpeg to PATH."
    )


def _run_ffmpeg(args: List[str], check: bool = True) -> subprocess.CompletedProcess:
    ff = get_ffmpeg_exe()
    return subprocess.run(
        [ff, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def _parse_hms_duration(stderr: str) -> float:
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if not m:
        return 0.0
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def probe_video(path: str) -> VideoInfo:
    """Probe video dimensions, fps, exact frame count, color space, and audio presence."""
    p = _run_ffmpeg(["-i", path], check=False)
    stderr = p.stderr

    duration = _parse_hms_duration(stderr)
    v_line = ""
    has_audio = False
    for line in stderr.splitlines():
        if "Stream #" in line and "Video:" in line and not v_line:
            v_line = line
        if "Stream #" in line and "Audio:" in line:
            has_audio = True

    if not v_line:
        raise ValueError(f"No video stream found in {path}")

    # Resolution
    m_res = re.search(r",\s*(\d{2,5})x(\d{2,5})\b", v_line)
    width, height = (int(m_res.group(1)), int(m_res.group(2))) if m_res else (0, 0)

    # FPS
    m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", v_line)
    fps = float(m_fps.group(1)) if m_fps else 30.0

    # Pixel format & colorspace
    m_pix = re.search(r"Video:\s*[^,]+,\s*([a-z0-9_]+)(?:\(([^)]*)\))?", v_line)
    pix_fmt = m_pix.group(1) if m_pix else "yuv420p"
    color_meta = m_pix.group(2) if (m_pix and m_pix.group(2)) else ""
    colorspace = "bt709" if "bt709" in color_meta.lower() else ""

    # Exact total frame count via fast stream copy
    p_cnt = _run_ffmpeg(["-i", path, "-map", "0:v:0", "-c", "copy", "-f", "null", "-"], check=False)
    frames_matches = re.findall(r"frame=\s*(\d+)", p_cnt.stderr)
    total_frames = int(frames_matches[-1]) if frames_matches else int(round(duration * fps))
    if duration <= 0 and total_frames > 0:
        duration = total_frames / fps

    return VideoInfo(
        path=os.path.abspath(path),
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration=duration,
        pix_fmt=pix_fmt,
        colorspace=colorspace,
        has_audio=has_audio,
    )


def probe_audio(path: str) -> AudioInfo:
    """Probe audio duration, sample rate, and channels."""
    p = _run_ffmpeg(["-i", path], check=False)
    stderr = p.stderr
    duration = _parse_hms_duration(stderr)

    a_line = ""
    for line in stderr.splitlines():
        if "Stream #" in line and "Audio:" in line:
            a_line = line
            break
    if not a_line:
        raise ValueError(f"No audio stream found in {path}")

    m_sr = re.search(r"(\d+)\s*Hz", a_line)
    sr = int(m_sr.group(1)) if m_sr else 44100
    channels = 1 if "mono" in a_line.lower() else 2

    # Measure exact decoded duration via pcm_s16le null decode if container duration is estimated
    p_exact = _run_ffmpeg(["-i", path, "-vn", "-f", "null", "-"], check=False)
    t_matches = re.findall(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", p_exact.stderr)
    if t_matches:
        h, m, s = t_matches[-1]
        exact_dur = int(h) * 3600 + int(m) * 60 + float(s)
        if exact_dur > 0:
            duration = exact_dur

    return AudioInfo(
        path=os.path.abspath(path),
        duration=duration,
        sample_rate=sr,
        channels=channels,
    )


def detect_scene_cuts(
    video_path: str,
    fps: float,
    total_frames: int,
    threshold: float = 0.25,
    min_shot_sec: float = 0.5,
) -> List[int]:
    """Detect 0-indexed hard-cut start frame numbers (excluding frame 0)."""
    p = _run_ffmpeg(
        ["-i", video_path, "-vf", f"select='gt(scene,{threshold})',showinfo", "-f", "null", "-"],
        check=False,
    )
    raw_cuts: List[int] = []
    for line in p.stderr.splitlines():
        m_t = re.search(r"pts_time:\s*([0-9.]+)", line)
        if m_t:
            frame_idx = int(round(float(m_t.group(1)) * fps))
            if 0 < frame_idx < total_frames:
                raw_cuts.append(frame_idx)

    # Deduplicate and filter micro-flashes shorter than min_shot_sec
    min_gap = max(1, int(round(min_shot_sec * fps)))
    filtered: List[int] = []
    prev = 0
    for c in sorted(set(raw_cuts)):
        if c - prev >= min_gap and total_frames - c >= min_gap // 2:
            filtered.append(c)
            prev = c
    return filtered


def cuts_to_shots(cuts: List[int], total_frames: int) -> List[Tuple[int, int]]:
    """Convert cut frame list into half-open shot spans [(start_frame, end_frame), ...]."""
    pts = [0] + sorted(c for c in cuts if 0 < c < total_frames) + [total_frames]
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1) if pts[i + 1] > pts[i]]


def extract_wav(
    input_path: str,
    out_wav: str,
    sample_rate: int = 16000,
    bandpass: Optional[Tuple[int, int]] = None,
) -> str:
    """Extract 16-bit mono PCM WAV (optionally vocal-bandpass filtered)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    cmd = ["-y", "-i", input_path, "-vn"]
    if bandpass is not None:
        lo, hi = bandpass
        cmd += ["-af", f"highpass=f={lo},lowpass=f={hi}"]
    cmd += ["-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", out_wav]
    _run_ffmpeg(cmd, check=True)
    return out_wav


def load_wav_samples(wav_path: str) -> Tuple[int, Tuple[int, ...]]:
    """Load mono 16-bit PCM WAV samples into a tuple of signed ints."""
    with wave.open(wav_path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    return sr, struct.unpack(f"<{n}h", raw)
