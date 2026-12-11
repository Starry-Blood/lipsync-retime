"""Director Retiming Solver: converts shot alignment + motion analysis into a frame-exact plan.json.

Core editorial principles:
1. Active singing/speaking spans in constant-lag shots stay locked at exact 1.000x original frames.
2. Inter-shot timing deltas are absorbed inside closed-mouth silent tails/leads:
   - Expansion (need more time): prefer optical-flow slow-mo on the calmer (lower localized motion) side.
   - Compression (need less time): trim static dead-air tail frames first, preserving incoming opening gestures.
3. Final shot tail protection: optionally keep trailing emotional hold / slow blink at 1.000x with smooth audio fade.
4. All segment boundaries use exact integer frame counts for zero-drift concat rendering.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from .motion import evaluate_segment_motion


@dataclass
class PlanSegment:
    index: int
    shot_index: int
    label: str
    src_start_frame: int
    src_end_frame: int  # exclusive
    tgt_start_frame: int
    tgt_end_frame: int  # exclusive
    speed: float
    optical_flow: bool
    optical_flow_safe: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _merge_contiguous_1x(segments: List[PlanSegment]) -> List[PlanSegment]:
    """Merge adjacent 1.000x untouched segments that belong to the same shot with contiguous frames."""
    if not segments:
        return []
    merged: List[PlanSegment] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        prev_sf = prev.src_end_frame - prev.src_start_frame
        prev_tf = prev.tgt_end_frame - prev.tgt_start_frame
        cur_sf = seg.src_end_frame - seg.src_start_frame
        cur_tf = seg.tgt_end_frame - seg.tgt_start_frame
        if (
            prev.shot_index == seg.shot_index
            and prev_sf == prev_tf
            and cur_sf == cur_tf
            and not prev.optical_flow
            and not seg.optical_flow
            and prev.src_end_frame == seg.src_start_frame
            and prev.tgt_end_frame == seg.tgt_start_frame
        ):
            merged[-1] = PlanSegment(
                index=prev.index,
                shot_index=prev.shot_index,
                label=f"S{prev.shot_index + 1}_1x",
                src_start_frame=prev.src_start_frame,
                src_end_frame=seg.src_end_frame,
                tgt_start_frame=prev.tgt_start_frame,
                tgt_end_frame=seg.tgt_end_frame,
                speed=1.0,
                optical_flow=False,
                optical_flow_safe=prev.optical_flow_safe and seg.optical_flow_safe,
                reason=f"{prev.reason} + {seg.reason}",
            )
        else:
            merged.append(seg)
    for idx, seg in enumerate(merged):
        seg.index = idx
    return merged


def build_retiming_plan(
    analysis: Dict[str, Any],
    tail_mode: str = "keep",
    max_tail_hold_s: float = 1.0,
    min_slowmo_speed: float = 0.40,
    max_lead_speed: float = 1.50,
    audio_fade_out_s: float = 0.20,
) -> Dict[str, Any]:
    """Solve exact frame-level piecewise retiming plan from analysis data."""
    fps: float = float(analysis["video"]["fps"])
    total_src_frames: int = int(analysis["video"]["total_frames"])
    tgt_audio_dur: float = float(analysis["audio"]["duration"])
    tgt_audio_frames: int = int(round(tgt_audio_dur * fps))
    shots: List[Dict[str, Any]] = analysis["shots"]
    mean_mads: List[float] = analysis["motion"]["mean_mads"]
    peak_mads: List[float] = analysis["motion"]["peak_mads"]

    warnings: List[str] = []
    if not shots:
        raise ValueError("No shots present in analysis.")

    # Step 1: Compute ideal target vocal anchor frames for every shot
    # Each shot has vocal source span [vf0, vf1) mapped to ideal target span [tvf0, tvf1)
    shot_anchors: List[Dict[str, Any]] = []
    for sh in shots:
        f0 = int(sh["start_frame"])
        f1 = int(sh["end_frame"])
        vf0 = max(f0, min(f1, int(sh["vocal_start_frame"])))
        vf1 = max(vf0, min(f1, int(sh["vocal_end_frame"])))
        if vf1 - vf0 < 2:
            vf0, vf1 = f0, f1

        knots = sh.get("knots") or [[vf0 / fps, vf0 / fps - sh["lag_s"]], [vf1 / fps, vf1 / fps - sh["lag_s"]]]
        lag_start = knots[0][0] - knots[0][1]
        lag_end = knots[-1][0] - knots[-1][1]

        tvf0 = max(0, int(round((vf0 / fps - lag_start) * fps)))
        if sh["mode"] == "constant":
            tvf1 = tvf0 + (vf1 - vf0)
        else:
            tvf1 = max(tvf0 + 1, int(round((vf1 / fps - lag_end) * fps)))

        if sh.get("confidence", 1.0) < 0.50:
            warnings.append(
                f"Shot {sh['shot_index'] + 1} has low alignment confidence ({sh['confidence']:.2f}); verify visually."
            )

        shot_anchors.append(
            {
                "shot_index": sh["shot_index"],
                "f0": f0,
                "f1": f1,
                "vf0": vf0,
                "vf1": vf1,
                "tvf0": tvf0,
                "tvf1": tvf1,
                "mode": sh["mode"],
                "lag_s": float(sh["lag_s"]),
                "knots": knots,
            }
        )

    # Step 2: Emit ordered PlanSegments with exact integer frames
    raw_segments: List[PlanSegment] = []
    cur_tgt_f = 0

    def _add_seg(
        shot_idx: int,
        label: str,
        sf0: int,
        sf1: int,
        tf_count: int,
        allow_optflow: bool,
        reason: str,
    ) -> None:
        nonlocal cur_tgt_f
        sf_count = sf1 - sf0
        if sf_count <= 0 or tf_count <= 0:
            return
        spd = sf_count / tf_count
        mp = evaluate_segment_motion(mean_mads, peak_mads, sf0, sf1)
        use_mi = allow_optflow and (spd < 0.92) and mp.optical_flow_safe
        if allow_optflow and (spd < 0.85) and not mp.optical_flow_safe:
            warnings.append(
                f"{label} slows to {spd:.2f}x on high-motion frames (p95={mp.max_p95:.3f}); "
                f"optical flow disabled to prevent ghosting."
            )
        if spd < 0.35 or spd > 1.85:
            warnings.append(
                f"{label} uses aggressive speed {spd:.2f}x (src {sf_count}f -> tgt {tf_count}f); review recommended."
            )
        raw_segments.append(
            PlanSegment(
                index=len(raw_segments),
                shot_index=shot_idx,
                label=label,
                src_start_frame=sf0,
                src_end_frame=sf1,
                tgt_start_frame=cur_tgt_f,
                tgt_end_frame=cur_tgt_f + tf_count,
                speed=round(spd, 4),
                optical_flow=use_mi,
                optical_flow_safe=mp.optical_flow_safe,
                reason=reason,
            )
        )
        cur_tgt_f += tf_count

    # Lead of Shot 0 (from frame 0 to first vocal start)
    first = shot_anchors[0]
    if first["vf0"] > 0 and first["tvf0"] > 0:
        _add_seg(0, "S1_lead", 0, first["vf0"], first["tvf0"], allow_optflow=True, reason="Shot 1 silent lead")
    elif first["vf0"] > 0 and first["tvf0"] == 0:
        # Target starts immediately while Shot 1 has slight lead; absorb cleanly into Shot 1 start
        first["vf0"] = 0

    for k, anc in enumerate(shot_anchors):
        s_idx = anc["shot_index"]
        f0, f1 = anc["f0"], anc["f1"]
        vf0, vf1 = anc["vf0"], anc["vf1"]
        tvf0, tvf1 = anc["tvf0"], anc["tvf1"]

        # Ensure cur_tgt_f matches tvf0 (for k > 0 this was solved by the boundary step below)
        if k == 0 and cur_tgt_f < tvf0:
            # Tiny startup offset: absorb into first vocal segment
            tvf0 = cur_tgt_f

        # Emit active vocal span of Shot k
        if anc["mode"] == "constant":
            # Lock singing at exact 1.000x (or if Shot 0 absorbed a tiny <=2 frame startup shift, keep smooth)
            target_len = max(1, tvf1 - cur_tgt_f)
            if abs(target_len - (vf1 - vf0)) <= 1:
                target_len = vf1 - vf0
            _add_seg(
                s_idx,
                f"S{s_idx + 1}_vocal",
                vf0,
                vf1,
                target_len,
                allow_optflow=False,
                reason=f"Active vocal locked (lag={anc['lag_s']:+.3f}s)",
            )
        else:
            # Piecewise internal knots within Shot k
            knots = anc["knots"]
            prev_sf = vf0
            for j in range(1, len(knots)):
                ks_f = vf1 if j == len(knots) - 1 else max(prev_sf + 1, min(vf1 - 1, int(round(knots[j][0] * fps))))
                kt_f = tvf1 if j == len(knots) - 1 else max(cur_tgt_f + 1, int(round(knots[j][1] * fps)))
                tf_len = max(1, kt_f - cur_tgt_f)
                _add_seg(
                    s_idx,
                    f"S{s_idx + 1}_part{j}",
                    prev_sf,
                    ks_f,
                    tf_len,
                    allow_optflow=True,
                    reason=f"Internal drift knot {j}/{len(knots) - 1}",
                )
                prev_sf = ks_f

        # Boundary transition to Shot k+1 (or final tail if last shot)
        if k + 1 < len(shot_anchors):
            nxt = shot_anchors[k + 1]
            tail_sf0, tail_sf1 = vf1, f1
            lead_sf0, lead_sf1 = nxt["f0"], nxt["vf0"]
            T = max(0, tail_sf1 - tail_sf0)
            L = max(0, lead_sf1 - lead_sf0)
            G = nxt["tvf0"] - cur_tgt_f

            m_tail = evaluate_segment_motion(mean_mads, peak_mads, tail_sf0, tail_sf1) if T > 0 else None
            m_lead = evaluate_segment_motion(mean_mads, peak_mads, lead_sf0, lead_sf1) if L > 0 else None

            if G <= 0:
                # Outgoing shot's detected vocal tail slightly overlaps incoming shot's target start:
                # NEVER push downstream shots out of lip-sync; instead cleanly trim back the overlapping
                # trailing tail frames of the outgoing shot so incoming shot locks onto exact tvf0!
                overlap = -G
                lead_keep = min(L, int(math.ceil(L / max_lead_speed))) if L > 0 else 0
                need_trim = overlap + lead_keep
                if raw_segments and raw_segments[-1].shot_index == s_idx:
                    prev = raw_segments[-1]
                    prev_sf = prev.src_end_frame - prev.src_start_frame
                    prev_tf = prev.tgt_end_frame - prev.tgt_start_frame
                    max_trim = max(0, min(prev_tf - 6, int(round(0.85 * fps))))
                    trim_tf = min(need_trim, max_trim)
                    if trim_tf > 0 and prev_sf > 0 and prev_tf > 0:
                        trim_sf = max(1, min(prev_sf - 2, int(round(trim_tf * (prev_sf / prev_tf)))))
                        prev.src_end_frame -= trim_sf
                        prev.tgt_end_frame -= trim_tf
                        new_sf = prev.src_end_frame - prev.src_start_frame
                        new_tf = prev.tgt_end_frame - prev.tgt_start_frame
                        prev.speed = round(new_sf / max(1, new_tf), 4)
                        prev.reason += f" (trimmed {trim_tf}f tail to preserve next-shot sync)"
                        cur_tgt_f -= trim_tf
                        G = nxt["tvf0"] - cur_tgt_f
                if G > 0 and L > 0:
                    _add_seg(
                        nxt["shot_index"],
                        f"S{s_idx + 2}_lead",
                        lead_sf0,
                        lead_sf1,
                        G,
                        False,
                        f"Preserved opening gesture ({L}f -> {G}f)",
                    )
                elif G <= 0:
                    warnings.append(
                        f"Boundary S{s_idx + 1}->S{s_idx + 2} still overlaps by {-G} frames after tail trim; review recommended."
                    )
                    nxt["tvf0"] = cur_tgt_f
                    if nxt["mode"] == "constant":
                        nxt["tvf1"] = nxt["tvf0"] + (nxt["vf1"] - nxt["vf0"])
            elif G == T + L:
                if T > 0:
                    _add_seg(s_idx, f"S{s_idx + 1}_tail", tail_sf0, tail_sf1, T, False, "Natural 1x silent tail")
                if L > 0:
                    _add_seg(nxt["shot_index"], f"S{s_idx + 2}_lead", lead_sf0, lead_sf1, L, False, "Natural 1x silent lead")
            elif G > T + L:
                # EXPANSION needed: absorb into whichever silent side is calmer (optical-flow safe)!
                extra = G - (T + L)
                tail_tf, lead_tf = T, L

                tail_can = T > 0 and (m_tail is not None and m_tail.optical_flow_safe)
                lead_can = L > 0 and (m_lead is not None and m_lead.optical_flow_safe)

                # Rank preferred expansion order: optical-flow safe & calmer p95 first
                candidates: List[str] = []
                if tail_can and not lead_can:
                    candidates = ["tail", "lead"]
                elif lead_can and not tail_can:
                    candidates = ["lead", "tail"]
                elif T > 0 and L > 0:
                    assert m_tail is not None and m_lead is not None
                    candidates = ["tail", "lead"] if m_tail.max_p95 <= m_lead.max_p95 else ["lead", "tail"]
                elif T > 0:
                    candidates = ["tail"]
                elif L > 0:
                    candidates = ["lead"]

                rem = extra
                for side in candidates:
                    if rem <= 0:
                        break
                    if side == "tail" and T > 0:
                        max_tf = max(T, int(math.floor(T / min_slowmo_speed)))
                        add = min(rem, max_tf - tail_tf)
                        tail_tf += add
                        rem -= add
                    elif side == "lead" and L > 0:
                        max_tf = max(L, int(math.floor(L / min_slowmo_speed)))
                        add = min(rem, max_tf - lead_tf)
                        lead_tf += add
                        rem -= add

                # If still remaining (very wide silence gap), distribute to calmer existing side
                if rem > 0:
                    if T > 0 and (not candidates or candidates[0] == "tail"):
                        tail_tf += rem
                    elif L > 0:
                        lead_tf += rem
                    else:
                        # Neither tail nor lead existed — borrow 1 frame freeze from end of Shot k
                        tail_sf0 = max(f0, f1 - 1)
                        tail_sf1 = f1
                        T = 1
                        tail_tf = rem

                if T > 0:
                    _add_seg(
                        s_idx,
                        f"S{s_idx + 1}_tail",
                        tail_sf0,
                        tail_sf1,
                        tail_tf,
                        allow_optflow=True,
                        reason=f"Absorb breath gap ({T}f -> {tail_tf}f)",
                    )
                if L > 0:
                    _add_seg(
                        nxt["shot_index"],
                        f"S{s_idx + 2}_lead",
                        lead_sf0,
                        lead_sf1,
                        lead_tf,
                        allow_optflow=True,
                        reason=f"Incoming lead ({L}f -> {lead_tf}f)",
                    )
            else:
                # COMPRESSION needed (0 < G < T + L):
                # Preserve incoming shot's opening lead gesture (up to max_lead_speed),
                # and cleanly trim static dead-air tail frames from outgoing Shot k!
                min_lead_tf = int(math.ceil(L / max_lead_speed)) if L > 0 else 0
                min_settle = min(T, max(2, int(round(0.08 * fps)))) if T > 0 else 0

                if G >= L + min_settle:
                    # Keep incoming lead at 1.0x, trim excess dead-air tail of Shot k cleanly!
                    lead_tf = L
                    tail_keep = min(T, G - lead_tf)
                    if tail_keep > 0:
                        _add_seg(
                            s_idx,
                            f"S{s_idx + 1}_tail_trim",
                            tail_sf0,
                            tail_sf0 + tail_keep,
                            tail_keep,
                            False,
                            f"Trimmed {T - tail_keep} static tail frames",
                        )
                    if L > 0:
                        _add_seg(
                            nxt["shot_index"],
                            f"S{s_idx + 2}_lead",
                            lead_sf0,
                            lead_sf1,
                            lead_tf,
                            False,
                            "Preserved 1x opening gesture",
                        )
                elif G >= min_lead_tf + min_settle:
                    # Keep short breath settle at 1.0x on Shot k, gently speed up incoming lead (<= max_lead_speed)
                    tail_keep = min(T, min_settle)
                    lead_tf = G - tail_keep
                    if tail_keep > 0:
                        _add_seg(
                            s_idx,
                            f"S{s_idx + 1}_tail_trim",
                            tail_sf0,
                            tail_sf0 + tail_keep,
                            tail_keep,
                            False,
                            f"Kept {tail_keep}f settle, trimmed {T - tail_keep} dead tail frames",
                        )
                    if L > 0 and lead_tf > 0:
                        _add_seg(
                            nxt["shot_index"],
                            f"S{s_idx + 2}_lead",
                            lead_sf0,
                            lead_sf1,
                            lead_tf,
                            False,
                            f"Sped up opening gesture ({L}f -> {lead_tf}f)",
                        )
                else:
                    # Very tight gap: drop tail completely, fit lead into G
                    if L > 0:
                        _add_seg(
                            nxt["shot_index"],
                            f"S{s_idx + 2}_lead",
                            lead_sf0,
                            lead_sf1,
                            G,
                            False,
                            f"Compressed lead into tight gap ({L}f -> {G}f)",
                        )
                    elif T > 0:
                        _add_seg(
                            s_idx,
                            f"S{s_idx + 1}_tail_trim",
                            tail_sf0,
                            tail_sf0 + min(T, G),
                            G,
                            False,
                            "Trimmed tail into tight gap",
                        )
        else:
            # Final shot tail handling
            rem_src = f1 - vf1
            if tail_mode == "strict":
                rem_tgt = tgt_audio_frames - cur_tgt_f
                if rem_tgt > 0 and rem_src > 0:
                    use_src = min(rem_src, rem_tgt) if rem_src >= rem_tgt else rem_src
                    _add_seg(
                        s_idx,
                        f"S{s_idx + 1}_tail_strict",
                        vf1,
                        vf1 + use_src,
                        rem_tgt,
                        allow_optflow=True,
                        reason="Strict match to target audio end",
                    )
            else:
                # Keep natural ending hold / blink at 1.0x up to max_tail_hold_s past target audio end!
                max_end_tgt = tgt_audio_frames + int(round(max_tail_hold_s * fps))
                # Trim last 2 source frames if container tail has fade/padding artifacts
                usable_src = max(0, min(rem_src, total_src_frames - vf1 - 1))
                keep_f = min(usable_src, max(0, max_end_tgt - cur_tgt_f))
                if keep_f > 0:
                    _add_seg(
                        s_idx,
                        f"S{s_idx + 1}_tail_hold",
                        vf1,
                        vf1 + keep_f,
                        keep_f,
                        allow_optflow=False,
                        reason="Preserved 1x ending hold / expression tail",
                    )

    merged = _merge_contiguous_1x(raw_segments)

    # Compute expected cut frames in output timeline
    expected_cuts: List[int] = []
    for i in range(1, len(merged)):
        if merged[i].shot_index != merged[i - 1].shot_index:
            expected_cuts.append(merged[i].tgt_start_frame)

    total_tgt_frames = merged[-1].tgt_end_frame if merged else 0
    total_tgt_dur = total_tgt_frames / fps

    fade_start = max(0.0, tgt_audio_dur - audio_fade_out_s) if total_tgt_dur > tgt_audio_dur + 0.05 else 0.0
    fade_dur = min(audio_fade_out_s, tgt_audio_dur) if fade_start > 0 else 0.0

    return {
        "version": "0.1.0",
        "video": analysis["video"],
        "audio": analysis["audio"],
        "options": {
            "tail_mode": tail_mode,
            "max_tail_hold_s": max_tail_hold_s,
            "min_slowmo_speed": min_slowmo_speed,
            "max_lead_speed": max_lead_speed,
            "audio_fade_start_s": round(fade_start, 4),
            "audio_fade_dur_s": round(fade_dur, 4),
        },
        "summary": {
            "fps": fps,
            "total_target_frames": total_tgt_frames,
            "total_target_duration_s": round(total_tgt_dur, 4),
            "target_audio_duration_s": round(tgt_audio_dur, 4),
            "expected_cut_frames": expected_cuts,
            "expected_cut_times_s": [round(c / fps, 4) for c in expected_cuts],
            "num_segments": len(merged),
        },
        "warnings": warnings,
        "segments": [s.to_dict() for s in merged],
    }
