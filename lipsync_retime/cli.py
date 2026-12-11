"""Command-line interface for lipsync-retime."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .align import analyze_shots
from .media import (
    cuts_to_shots,
    detect_scene_cuts,
    extract_wav,
    load_wav_samples,
    probe_audio,
    probe_video,
)
from .motion import compute_frame_motion
from .planner import build_retiming_plan
from .renderer import render_plan
from .verify import generate_aligned_spectrograms, generate_verification_pack


def cmd_analyze(
    video: str,
    audio: str,
    workdir: str,
    scene_threshold: float = 0.25,
    render_specs: bool = True,
) -> Dict[str, Any]:
    os.makedirs(workdir, exist_ok=True)
    print(f"[analyze] Probing media...")
    v_info = probe_video(video)
    a_info = probe_audio(audio)
    if not v_info.has_audio:
        raise RuntimeError(
            "Source video has no audio track. lipsync-retime requires a reference audio track in the source video."
        )
    print(
        f"[analyze] Video: {v_info.width}x{v_info.height} @ {v_info.fps:.3f}fps, "
        f"{v_info.total_frames} frames ({v_info.duration:.3f}s)"
    )
    print(f"[analyze] Target audio: {a_info.duration:.3f}s ({a_info.sample_rate}Hz)")

    print(f"[analyze] Detecting hard cuts (threshold={scene_threshold})...")
    cuts = detect_scene_cuts(v_info.path, v_info.fps, v_info.total_frames, threshold=scene_threshold)
    shots = cuts_to_shots(cuts, v_info.total_frames)
    print(f"[analyze] Found {len(shots)} shots, cuts at frames {cuts}")

    print("[analyze] Computing per-frame localized motion profile...")
    mean_mads, peak_mads = compute_frame_motion(v_info.path)

    print("[analyze] Extracting 16kHz mono WAVs (raw, 250-3500Hz vocal, 800-3500Hz VAD)...")
    src_raw_wav = extract_wav(v_info.path, os.path.join(workdir, "src_raw.wav"), 16000)
    tgt_raw_wav = extract_wav(a_info.path, os.path.join(workdir, "tgt_raw.wav"), 16000)
    src_vox_wav = extract_wav(v_info.path, os.path.join(workdir, "src_vocal.wav"), 16000, (250, 3500))
    tgt_vox_wav = extract_wav(a_info.path, os.path.join(workdir, "tgt_vocal.wav"), 16000, (250, 3500))
    src_vad_wav = extract_wav(v_info.path, os.path.join(workdir, "src_vad.wav"), 16000, (800, 3500))

    sr, src_raw = load_wav_samples(src_raw_wav)
    _, tgt_raw = load_wav_samples(tgt_raw_wav)
    _, src_vox = load_wav_samples(src_vox_wav)
    _, tgt_vox = load_wav_samples(tgt_vox_wav)
    _, src_vad = load_wav_samples(src_vad_wav)

    print("[analyze] Running Chroma key-shift DTW + 10ms per-shot alignment...")
    key_shift, dtw_cost, shot_aligns = analyze_shots(
        shots, v_info.fps, src_raw, tgt_raw, src_vox, tgt_vox, src_vad, sr
    )
    print(f"[analyze] Best key shift: {key_shift} semitones (DTW cost={dtw_cost:.4f})")
    for sa in shot_aligns:
        print(
            f"  Shot {sa.shot_index + 1} [{sa.start_frame:4d}..{sa.end_frame:4d}) "
            f"vocal [{sa.vocal_start_s:5.2f}-{sa.vocal_end_s:5.2f}s] "
            f"mode={sa.mode:9s} lag={sa.lag_s:+6.3f}s conf={sa.confidence:.2f}"
        )

    analysis: Dict[str, Any] = {
        "version": __version__,
        "video": v_info.to_dict(),
        "audio": a_info.to_dict(),
        "cuts": cuts,
        "key_shift_semitones": key_shift,
        "dtw_cost": dtw_cost,
        "shots": [s.to_dict() for s in shot_aligns],
        "motion": {
            "mean_mads": [round(x, 5) for x in mean_mads],
            "peak_mads": [round(x, 5) for x in peak_mads],
        },
    }

    out_json = os.path.join(workdir, "analysis.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)
    print(f"[analyze] Saved {out_json}")

    if render_specs:
        print("[analyze] Rendering aligned spectrograms...")
        spec_paths = generate_aligned_spectrograms(analysis, os.path.join(workdir, "verify"))
        print(f"[analyze] Generated {len(spec_paths)} spectrogram images in {os.path.join(workdir, 'verify')}")

    return analysis


def cmd_plan(
    workdir: str,
    tail_mode: str = "keep",
    max_tail_hold_s: float = 1.0,
    min_slowmo_speed: float = 0.40,
    max_lead_speed: float = 1.50,
) -> Dict[str, Any]:
    analysis_path = os.path.join(workdir, "analysis.json")
    with open(analysis_path, "r", encoding="utf-8") as f:
        analysis = json.load(f)

    plan = build_retiming_plan(
        analysis,
        tail_mode=tail_mode,
        max_tail_hold_s=max_tail_hold_s,
        min_slowmo_speed=min_slowmo_speed,
        max_lead_speed=max_lead_speed,
    )
    out_plan = os.path.join(workdir, "plan.json")
    with open(out_plan, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)

    fps = plan["summary"]["fps"]
    print(f"[plan] Generated {out_plan} ({plan['summary']['num_segments']} segments, {plan['summary']['total_target_duration_s']:.3f}s):")
    for seg in plan["segments"]:
        sf0, sf1 = seg["src_start_frame"], seg["src_end_frame"]
        tf0, tf1 = seg["tgt_start_frame"], seg["tgt_end_frame"]
        print(
            f"  {seg['index']:2d} {seg['label']:16s} src[{sf0:4d}..{sf1:4d}) -> tgt[{tf0:4d}..{tf1:4d}) "
            f"({tf0/fps:5.2f}-{tf1/fps:5.2f}s) spd={seg['speed']:.3f}x mi={seg['optical_flow']} | {seg['reason']}"
        )
    for w in plan.get("warnings", []):
        print(f"  [WARN] {w}")
    return plan


def cmd_render(
    workdir: str,
    output: str,
    crf: int = 15,
    preset: str = "medium",
    audio_bitrate: str = "256k",
) -> Dict[str, Any]:
    plan_path = os.path.join(workdir, "plan.json")
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)

    print(f"[render] Rendering {output} (crf={crf}, preset={preset})...")
    stats = render_plan(plan, output, crf=crf, preset=preset, audio_bitrate=audio_bitrate)
    stats_path = os.path.join(workdir, "render_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(
        f"[render] Done! {stats['output_path']} ({stats['file_size_bytes']:,} bytes, "
        f"{stats['actual_frames']}f / {stats['actual_duration_s']:.3f}s)"
    )
    print(
        f"[render] Cut check -> expected={stats['expected_cut_frames']} "
        f"actual={stats['actual_cut_frames']} max_err={stats['max_cut_frame_error']}f"
    )
    return stats


def cmd_verify(workdir: str, output: str) -> Dict[str, Any]:
    with open(os.path.join(workdir, "plan.json"), "r", encoding="utf-8") as f:
        plan = json.load(f)
    stats_path = os.path.join(workdir, "render_stats.json")
    if os.path.isfile(stats_path):
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
    else:
        stats = {}

    v_dir = os.path.join(workdir, "verify")
    print(f"[verify] Generating visual QA pack in {v_dir}...")
    artifacts = generate_verification_pack(plan, output, stats, v_dir)
    print(f"[verify] Report -> {artifacts['report_md']}")
    if artifacts.get("cuts_strip"):
        print(f"[verify] Cuts strip -> {artifacts['cuts_strip']}")
    for s in artifacts.get("optflow_sheets", []):
        print(f"[verify] Optflow sheet -> {s}")
    return artifacts


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lipsync-retime",
        description="Shot-aware, non-destructive audio-driven video retiming for lip-sync alignment.",
    )
    parser.add_argument("--version", action="version", version=f"lipsync-retime {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser("analyze", help="Analyze video shots, motion, and dual-track audio alignment")
    p_an.add_argument("video", help="Source video path (must include reference audio)")
    p_an.add_argument("audio", help="Target replacement audio path (mp3/wav/m4a)")
    p_an.add_argument("-o", "--workdir", required=True, help="Working directory for analysis artifacts")
    p_an.add_argument("--scene-threshold", type=float, default=0.25, help="FFmpeg scene cut threshold (default 0.25)")
    p_an.add_argument("--no-specs", action="store_true", help="Skip aligned spectrogram generation")

    p_pl = sub.add_parser("plan", help="Generate editable director retiming plan.json")
    p_pl.add_argument("workdir", help="Working directory containing analysis.json")
    p_pl.add_argument("--tail-mode", choices=["keep", "strict"], default="keep", help="Keep trailing hold/blink or cut strictly at audio end")
    p_pl.add_argument("--max-tail", type=float, default=1.0, help="Max seconds to hold past target audio end when tail-mode=keep")
    p_pl.add_argument("--min-slowmo", type=float, default=0.40, help="Minimum slow-motion speed ratio for breath expansion")
    p_pl.add_argument("--max-lead-speed", type=float, default=1.50, help="Max gentle speedup for incoming opening gestures")

    p_rn = sub.add_parser("render", help="Render frame-exact output video from plan.json")
    p_rn.add_argument("workdir", help="Working directory containing plan.json")
    p_rn.add_argument("-o", "--output", required=True, help="Output video path (.mp4/.mov)")
    p_rn.add_argument("--crf", type=int, default=15, help="x264 CRF quality (default 15)")
    p_rn.add_argument("--preset", default="medium", help="x264 preset (default medium)")
    p_rn.add_argument("--audio-bitrate", default="256k", help="AAC audio bitrate (default 256k)")

    p_vf = sub.add_parser("verify", help="Generate visual QA pack (cut strips, optical-flow sheets, report.md)")
    p_vf.add_argument("workdir", help="Working directory containing plan.json")
    p_vf.add_argument("output", help="Rendered output video path")

    p_run = sub.add_parser("run", help="One-shot pipeline: analyze -> plan -> render -> verify")
    p_run.add_argument("video", help="Source video path")
    p_run.add_argument("audio", help="Target replacement audio path")
    p_run.add_argument("-o", "--output", required=True, help="Output video path (.mp4/.mov)")
    p_run.add_argument("--workdir", default="", help="Optional working directory (defaults to <output>_work)")
    p_run.add_argument("--scene-threshold", type=float, default=0.25)
    p_run.add_argument("--tail-mode", choices=["keep", "strict"], default="keep")
    p_run.add_argument("--max-tail", type=float, default=1.0)
    p_run.add_argument("--min-slowmo", type=float, default=0.40)
    p_run.add_argument("--max-lead-speed", type=float, default=1.50)
    p_run.add_argument("--crf", type=int, default=15)
    p_run.add_argument("--preset", default="medium")

    args = parser.parse_args(argv)
    if args.command == "analyze":
        cmd_analyze(args.video, args.audio, args.workdir, args.scene_threshold, not args.no_specs)
    elif args.command == "plan":
        cmd_plan(args.workdir, args.tail_mode, args.max_tail, args.min_slowmo, args.max_lead_speed)
    elif args.command == "render":
        cmd_render(args.workdir, args.output, args.crf, args.preset, args.audio_bitrate)
    elif args.command == "verify":
        cmd_verify(args.workdir, args.output)
    elif args.command == "run":
        wd = args.workdir or (os.path.splitext(os.path.abspath(args.output))[0] + "_work")
        cmd_analyze(args.video, args.audio, wd, args.scene_threshold, render_specs=True)
        cmd_plan(wd, args.tail_mode, args.max_tail, args.min_slowmo, args.max_lead_speed)
        cmd_render(wd, args.output, args.crf, args.preset)
        cmd_verify(wd, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
