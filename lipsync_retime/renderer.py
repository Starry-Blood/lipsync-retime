"""Frame-exact FFmpeg rendering engine driven by plan.json."""

from __future__ import annotations

import os
import subprocess
from typing import Any, Dict, List

from .media import detect_scene_cuts, get_ffmpeg_exe, probe_video


def _fmt_fps(fps: float) -> str:
    if abs(fps - round(fps)) < 1e-3:
        return str(int(round(fps)))
    if abs(fps - 29.97) < 0.01:
        return "30000/1001"
    if abs(fps - 23.976) < 0.01:
        return "24000/1001"
    if abs(fps - 59.94) < 0.01:
        return "60000/1001"
    return f"{fps:.6f}"


def build_filter_complex(plan: Dict[str, Any]) -> str:
    """Build exact frame-locked FFmpeg filter_complex with setpts=N/(FPS*TB) zero-drift concat."""
    fps = float(plan["summary"]["fps"])
    fps_str = _fmt_fps(fps)
    total_src_frames = int(plan["video"]["total_frames"])
    total_tgt_dur = float(plan["summary"]["total_target_duration_s"])
    segments: List[Dict[str, Any]] = plan["segments"]

    n = len(segments)
    split_labels = "".join(f"[in{i}]" for i in range(n))
    fc_parts: List[str] = [f"[0:v]split={n}{split_labels}"]
    concat_in: List[str] = []

    for i, seg in enumerate(segments):
        f0 = int(seg["src_start_frame"])
        f1 = int(seg["src_end_frame"])
        tf = int(seg["tgt_end_frame"]) - int(seg["tgt_start_frame"])
        sf = f1 - f0
        mi = bool(seg["optical_flow"])

        if sf == tf and not mi:
            # Pure 1.000x untouched original frames!
            chain = f"[in{i}]trim=start_frame={f0}:end_frame={f1},setpts=N/({fps_str}*TB)[v{i}]"
        elif mi:
            factor = tf / sf
            # Check whether we can safely look ahead 1 frame inside the same shot
            next_same_shot = (
                i + 1 < n
                and segments[i + 1]["shot_index"] == seg["shot_index"]
                and f1 < total_src_frames
            )
            if next_same_shot:
                chain = (
                    f"[in{i}]trim=start_frame={f0}:end_frame={f1 + 1},setpts=(PTS-STARTPTS)*{factor:.8f},"
                    f"minterpolate=fps={fps_str}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
                    f"tpad=stop_mode=clone:stop=5,trim=start_frame=0:end_frame={tf},setpts=N/({fps_str}*TB)[v{i}]"
                )
            else:
                # End of shot: clone tail frame before setpts so minterpolate never stops short
                chain = (
                    f"[in{i}]trim=start_frame={f0}:end_frame={f1},setpts=PTS-STARTPTS,"
                    f"tpad=stop_mode=clone:stop=2,setpts=PTS*{factor:.8f},"
                    f"minterpolate=fps={fps_str}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
                    f"tpad=stop_mode=clone:stop=5,trim=start_frame=0:end_frame={tf},setpts=N/({fps_str}*TB)[v{i}]"
                )
        else:
            factor = tf / sf
            chain = (
                f"[in{i}]trim=start_frame={f0}:end_frame={f1},setpts=(PTS-STARTPTS)*{factor:.8f},"
                f"fps={fps_str},tpad=stop_mode=clone:stop=3,trim=start_frame=0:end_frame={tf},"
                f"setpts=N/({fps_str}*TB)[v{i}]"
            )
        fc_parts.append(chain)
        concat_in.append(f"[v{i}]")

    fc_parts.append("".join(concat_in) + f"concat=n={n}:v=1:a=0,fps={fps_str}[vout]")

    # Audio chain: replace with target audio, optional smooth fade-out & quiet padding for ending tail hold
    opts = plan.get("options", {})
    fade_st = float(opts.get("audio_fade_start_s", 0.0))
    fade_d = float(opts.get("audio_fade_dur_s", 0.0))
    a_filters: List[str] = []
    if fade_st > 0.0 and fade_d > 0.01:
        a_filters.append(f"afade=t=out:st={fade_st:.4f}:d={fade_d:.4f}:curve=qsin")
    a_filters.append(f"apad=whole_dur={total_tgt_dur:.6f}")
    a_filters.append(f"atrim=duration={total_tgt_dur:.6f}")
    fc_parts.append("[1:a]" + ",".join(a_filters) + "[aout]")

    return ";".join(fc_parts)


def render_plan(
    plan: Dict[str, Any],
    output_path: str,
    crf: int = 15,
    preset: str = "medium",
    audio_bitrate: str = "256k",
    assert_cuts: bool = True,
) -> Dict[str, Any]:
    """Execute FFmpeg render from plan.json and optionally verify exact output cut frames."""
    ff = get_ffmpeg_exe()
    src_video = plan["video"]["path"]
    tgt_audio = plan["audio"]["path"]
    colorspace = plan["video"].get("colorspace", "")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fc = build_filter_complex(plan)

    cmd = [
        ff, "-y",
        "-i", src_video,
        "-i", tgt_audio,
        "-filter_complex", fc,
        "-map", "[vout]",
        "-map", "[aout]",
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", preset,
        "-pix_fmt", "yuv420p",
    ]
    if colorspace == "bt709":
        cmd += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    cmd += [
        "-c:a", "aac",
        "-b:a", audio_bitrate,
        "-ar", "44100",
        "-movflags", "+faststart",
        output_path,
    ]

    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg render failed:\n{res.stderr[-2500:]}")

    out_info = probe_video(output_path)
    expected_cuts: List[int] = plan["summary"]["expected_cut_frames"]
    actual_cuts: List[int] = []
    cut_errors: List[int] = []

    if assert_cuts and expected_cuts:
        actual_cuts = detect_scene_cuts(output_path, out_info.fps, out_info.total_frames, threshold=0.25)
        for exp in expected_cuts:
            if actual_cuts:
                nearest = min(actual_cuts, key=lambda c: abs(c - exp))
                cut_errors.append(nearest - exp)

    return {
        "output_path": os.path.abspath(output_path),
        "file_size_bytes": os.path.getsize(output_path),
        "actual_frames": out_info.total_frames,
        "expected_frames": plan["summary"]["total_target_frames"],
        "actual_duration_s": round(out_info.duration, 4),
        "expected_cut_frames": expected_cuts,
        "actual_cut_frames": actual_cuts,
        "cut_frame_errors": cut_errors,
        "max_cut_frame_error": max((abs(e) for e in cut_errors), default=0),
    }
