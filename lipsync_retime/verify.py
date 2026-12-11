"""Visual verification artifacts (aligned spectrograms, cut strips, optical-flow sheets, report.md)."""

from __future__ import annotations

import json
import math
import os
import subprocess
from typing import Any, Dict, List

from .media import get_ffmpeg_exe


def _font_expr() -> str:
    """Return a cross-platform drawtext font option."""
    win_arial = r"C:\Windows\Fonts\arial.ttf"
    if os.path.isfile(win_arial):
        return "fontfile='C\\:/Windows/Fonts/arial.ttf':"
    return ""


def generate_aligned_spectrograms(
    analysis: Dict[str, Any],
    out_dir: str,
) -> List[str]:
    """Render stacked source-vs-target 0-4kHz spectrograms per shot shifted by detected lag."""
    ff = get_ffmpeg_exe()
    src = analysis["video"]["path"]
    tgt = analysis["audio"]["path"]
    os.makedirs(out_dir, exist_ok=True)
    font = _font_expr()
    paths: List[str] = []

    for sh in analysis["shots"]:
        idx = sh["shot_index"] + 1
        s0 = float(sh["start_s"])
        s1 = float(sh["end_s"])
        lag = float(sh["lag_s"])
        dur = min(s1 - s0, max(0.5, float(analysis["audio"]["duration"]) - max(0.0, s0 - lag)))
        if dur < 0.4:
            continue
        t0 = max(0.0, s0 - lag)
        tmp_s = os.path.join(out_dir, f"_tmp_sp_s_{idx}.png")
        tmp_t = os.path.join(out_dir, f"_tmp_sp_t_{idx}.png")
        out_png = os.path.join(out_dir, f"spec_shot_{idx:02d}.png")

        subprocess.run(
            [
                ff, "-y", "-ss", f"{s0:.3f}", "-t", f"{dur:.3f}", "-i", src,
                "-vn", "-af", "aresample=8000,highpass=f=180",
                "-lavfi", "showspectrumpic=s=1200x240:legend=0:scale=log:color=intensity:drange=70",
                tmp_s,
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                ff, "-y", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", tgt,
                "-af", "aresample=8000,highpass=f=180",
                "-lavfi", "showspectrumpic=s=1200x240:legend=0:scale=log:color=intensity:drange=70",
                tmp_t,
            ],
            check=True,
            capture_output=True,
        )

        draw_cmds: List[str] = []
        n_ticks = int(dur / 0.5) + 1
        for k in range(n_ticks):
            dt = k * 0.5
            if dt > dur:
                break
            x = int(dt / dur * 1200)
            draw_cmds.append(f"drawbox=x={x}:y=0:w=1:h=480:color=cyan@0.5:t=fill")
            draw_cmds.append(
                f"drawtext={font}text='s{s0 + dt:.1f}':x={x + 3}:y=4:fontsize=14:fontcolor=yellow:box=1:boxcolor=black@0.7"
            )
            draw_cmds.append(
                f"drawtext={font}text='t{t0 + dt:.1f}':x={x + 3}:y=244:fontsize=14:fontcolor=lime:box=1:boxcolor=black@0.7"
            )
        vf = "vstack=inputs=2," + ",".join(draw_cmds)
        subprocess.run([ff, "-y", "-i", tmp_s, "-i", tmp_t, "-filter_complex", vf, out_png], check=True, capture_output=True)
        for tmp in (tmp_s, tmp_t):
            if os.path.exists(tmp):
                os.remove(tmp)
        paths.append(out_png)
    return paths


def generate_verification_pack(
    plan: Dict[str, Any],
    rendered_video: str,
    render_stats: Dict[str, Any],
    out_dir: str,
) -> Dict[str, Any]:
    """Generate cut-boundary strip, optical-flow frame sheets, and markdown/json QA report."""
    ff = get_ffmpeg_exe()
    os.makedirs(out_dir, exist_ok=True)
    font = _font_expr()
    artifacts: Dict[str, Any] = {"cuts_strip": None, "optflow_sheets": []}

    # 1. Cut boundary 3-before + 3-after verification strip
    cuts: List[int] = plan["summary"]["expected_cut_frames"]
    if cuts:
        sel_expr = "+".join(f"between(n,{max(0, c - 3)},{c + 2})" for c in cuts)
        cuts_jpg = os.path.join(out_dir, "verify_cuts.jpg")
        subprocess.run(
            [
                ff, "-y", "-i", rendered_video,
                "-vf", f"select='{sel_expr}',setpts=PTS-STARTPTS,scale=220:-1,tile=6x{len(cuts)}",
                "-fps_mode", "vfr", "-frames:v", "1", "-q:v", "2", cuts_jpg,
            ],
            check=True,
            capture_output=True,
        )
        artifacts["cuts_strip"] = cuts_jpg

    # 2. Frame-by-frame contact sheets for every optical-flow segment (max 24 frames sample)
    for seg in plan["segments"]:
        if not seg.get("optical_flow"):
            continue
        t0 = int(seg["tgt_start_frame"])
        t1 = int(seg["tgt_end_frame"])
        span = t1 - t0
        # Cap at 24 frames (middle window if longer)
        if span > 24:
            mid = (t0 + t1) // 2
            t0, t1 = mid - 12, mid + 12
            span = 24
        cols = min(8, span)
        rows = max(1, math.ceil(span / cols))
        sheet = os.path.join(out_dir, f"verify_optflow_seg{seg['index']:02d}_{seg['label']}.jpg")
        vf = (
            f"trim=start_frame={t0}:end_frame={t1},setpts=PTS-STARTPTS,"
            f"scale=220:-1,"
            f"drawtext={font}text='f%{{eif\\:n+{t0}\\:d}}':x=6:y=6:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.75,"
            f"tile={cols}x{rows}"
        )
        subprocess.run(
            [ff, "-y", "-i", rendered_video, "-vf", vf, "-frames:v", "1", "-q:v", "2", sheet],
            check=True,
            capture_output=True,
        )
        artifacts["optflow_sheets"].append(sheet)

    # 3. Write report.md and report.json
    fps = float(plan["summary"]["fps"])
    lines: List[str] = [
        "# lipsync-retime QA Report",
        "",
        f"- **Source Video**: `{plan['video']['path']}` ({plan['video']['width']}x{plan['video']['height']} @ {fps:.3f}fps, {plan['video']['total_frames']} frames)",
        f"- **Target Audio**: `{plan['audio']['path']}` ({plan['audio']['duration']:.3f}s)",
        f"- **Rendered Output**: `{rendered_video}` ({render_stats.get('actual_frames', '?')} frames / {render_stats.get('actual_duration_s', '?')}s)",
        f"- **Cut Frame Accuracy**: expected `{render_stats.get('expected_cut_frames', [])}` vs actual `{render_stats.get('actual_cut_frames', [])}` (max error: **{render_stats.get('max_cut_frame_error', 0)} frames**)",
        "",
        "## Segment Plan",
        "",
        "| # | Shot | Label | Source Frames (s) | Target Frames (s) | Speed | Optical Flow | Reason |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for seg in plan["segments"]:
        sf0, sf1 = seg["src_start_frame"], seg["src_end_frame"]
        tf0, tf1 = seg["tgt_start_frame"], seg["tgt_end_frame"]
        lines.append(
            f"| {seg['index']} | S{seg['shot_index'] + 1} | `{seg['label']}` | "
            f"`{sf0}..{sf1}` ({sf0/fps:.2f}-{sf1/fps:.2f}s) | "
            f"`{tf0}..{tf1}` ({tf0/fps:.2f}-{tf1/fps:.2f}s) | "
            f"**{seg['speed']:.3f}x** | {'ON' if seg['optical_flow'] else 'off'} | {seg['reason']} |"
        )

    if plan.get("warnings"):
        lines += ["", "## Warnings", ""]
        for w in plan["warnings"]:
            lines.append(f"- ⚠️ {w}")

    report_md = os.path.join(out_dir, "report.md")
    with open(report_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    report_json = os.path.join(out_dir, "report.json")
    payload = {
        "render_stats": render_stats,
        "artifacts": artifacts,
        "warnings": plan.get("warnings", []),
        "summary": plan["summary"],
    }
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    artifacts["report_md"] = report_md
    artifacts["report_json"] = report_json
    return artifacts
