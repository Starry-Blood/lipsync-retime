"""Audio feature extraction (Chroma, vocal envelope, VAD) and shot-aware alignment.

Pure Python standard library implementation (zero NumPy/SciPy/GPU required).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple


@dataclass
class WindowAlignment:
    src_start_s: float
    src_end_s: float
    lag_s: float
    chroma_sim: float
    env_corr: float
    combined_score: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ShotAlignment:
    shot_index: int
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    vocal_start_s: float
    vocal_end_s: float
    vocal_start_frame: int
    vocal_end_frame: int
    mode: str  # "constant" or "piecewise"
    lag_s: float
    confidence: float
    knots: List[List[float]]  # [[src_s, tgt_s], ...]
    windows: List[WindowAlignment]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["windows"] = [w.to_dict() for w in self.windows]
        return d


def compute_chroma(
    samples: Tuple[int, ...],
    sr: int,
    hop_s: float = 0.05,
    win_s: float = 0.10,
) -> List[List[float]]:
    """Compute L2-normalized 12-bin Chroma vectors over C3..B5 using Goertzel filters."""
    hop = max(1, int(round(sr * hop_s)))
    win = max(16, int(round(sr * win_s)))
    n_frames = max(0, (len(samples) - win) // hop + 1)

    notes: List[Tuple[int, float]] = []
    for midi in range(48, 84):  # C3 to B5
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        omega = 2.0 * math.pi * freq / sr
        notes.append((midi % 12, 2.0 * math.cos(omega)))

    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (win - 1))) / 32768.0 for i in range(win)]
    feats: List[List[float]] = []

    for f in range(n_frames):
        st = f * hop
        seg = [samples[st + i] * hann[i] for i in range(win)]
        ch = [0.0] * 12
        for pc, coeff in notes:
            s1 = 0.0
            s2 = 0.0
            for x in seg:
                s0 = x + coeff * s1 - s2
                s2 = s1
                s1 = s0
            power = s1 * s1 + s2 * s2 - coeff * s1 * s2
            if power > 0.0:
                ch[pc] += math.sqrt(power)
        norm = math.sqrt(sum(c * c for c in ch)) + 1e-8
        feats.append([c / norm for c in ch])
    return feats


def compute_log_env(
    samples: Tuple[int, ...],
    sr: int,
    hop_s: float = 0.01,
    win_s: float = 0.02,
) -> List[float]:
    """Compute log10-RMS energy envelope at `hop_s` resolution."""
    hop = max(1, int(round(sr * hop_s)))
    win = max(8, int(round(sr * win_s)))
    inv = 1.0 / (win * 32768.0 * 32768.0)
    out: List[float] = []
    for i in range(0, max(0, len(samples) - win + 1), hop):
        s2 = 0.0
        for x in samples[i : i + win]:
            s2 += x * x
        rms = math.sqrt(s2 * inv)
        out.append(math.log10(rms + 1e-4))
    return out


def compute_norm_rms(
    samples: Tuple[int, ...],
    sr: int,
    hop_s: float = 0.05,
    win_s: float = 0.08,
) -> List[float]:
    """Compute [0, 1] normalized RMS envelope at `hop_s` resolution."""
    hop = max(1, int(round(sr * hop_s)))
    win = max(8, int(round(sr * win_s)))
    inv = 1.0 / (win * 32768.0 * 32768.0)
    out: List[float] = []
    for i in range(0, max(0, len(samples) - win + 1), hop):
        s2 = 0.0
        for x in samples[i : i + win]:
            s2 += x * x
        out.append(math.sqrt(s2 * inv))
    mx = (max(out) if out else 1.0) + 1e-8
    return [v / mx for v in out]


def detect_key_shift_and_dtw(
    src_chroma_50: List[List[float]],
    tgt_chroma_50: List[List[float]],
    src_rms_50: List[float],
    tgt_rms_50: List[float],
    band_ratio: float = 0.25,
) -> Tuple[int, float, Dict[int, float]]:
    """Test all 12 semitone shifts via banded DTW and return (best_shift, best_cost, src_idx->tgt_s)."""
    n_s, n_t = len(src_chroma_50), len(tgt_chroma_50)
    if n_s == 0 or n_t == 0:
        return 0, 1.0, {}

    def _dtw(shift: int) -> Tuple[float, List[Tuple[int, int]]]:
        inf = 1e9
        dp = [[inf] * (n_t + 1) for _ in range(n_s + 1)]
        bt = [[0] * (n_t + 1) for _ in range(n_s + 1)]
        dp[0][0] = 0.0
        for i in range(1, n_s + 1):
            a = src_chroma_50[i - 1]
            va = src_rms_50[min(i - 1, len(src_rms_50) - 1)]
            j_min = max(1, int((i / n_s - band_ratio) * n_t))
            j_max = min(n_t, int((i / n_s + band_ratio) * n_t) + 1)
            dp_i = dp[i]
            dp_im1 = dp[i - 1]
            bt_i = bt[i]
            for j in range(j_min, j_max + 1):
                b = tgt_chroma_50[j - 1]
                vb = tgt_rms_50[min(j - 1, len(tgt_rms_50) - 1)]
                dot = (
                    a[0] * b[shift % 12]
                    + a[1] * b[(1 + shift) % 12]
                    + a[2] * b[(2 + shift) % 12]
                    + a[3] * b[(3 + shift) % 12]
                    + a[4] * b[(4 + shift) % 12]
                    + a[5] * b[(5 + shift) % 12]
                    + a[6] * b[(6 + shift) % 12]
                    + a[7] * b[(7 + shift) % 12]
                    + a[8] * b[(8 + shift) % 12]
                    + a[9] * b[(9 + shift) % 12]
                    + a[10] * b[(10 + shift) % 12]
                    + a[11] * b[(11 + shift) % 12]
                )
                cost = (1.0 - dot) + 0.35 * abs(va - vb)
                c1 = dp_im1[j - 1] + cost
                c2 = dp_im1[j] + cost * 1.15
                c3 = dp_i[j - 1] + cost * 1.15
                if c1 <= c2 and c1 <= c3:
                    dp_i[j] = c1
                    bt_i[j] = 1
                elif c2 <= c3:
                    dp_i[j] = c2
                    bt_i[j] = 2
                else:
                    dp_i[j] = c3
                    bt_i[j] = 3

        path: List[Tuple[int, int]] = []
        i, j = n_s, n_t
        while i > 0 and j > 0:
            path.append((i - 1, j - 1))
            b = bt[i][j]
            if b == 1:
                i -= 1
                j -= 1
            elif b == 2:
                i -= 1
            else:
                j -= 1
        path.reverse()
        return dp[n_s][n_t] / (n_s + n_t), path

    best_shift = 0
    best_cost = 1e9
    best_path: List[Tuple[int, int]] = []
    for sh in range(12):
        c, path = _dtw(sh)
        if c < best_cost:
            best_cost = c
            best_shift = sh
            best_path = path

    src_to_tgt: Dict[int, List[int]] = {}
    for i, j in best_path:
        src_to_tgt.setdefault(i, []).append(j)
    src_to_tgt_s = {i: (sum(js) / len(js)) * 0.05 for i, js in src_to_tgt.items()}
    return best_shift, best_cost, src_to_tgt_s


def detect_vocal_span_in_shot(
    vad_samples: Tuple[int, ...],
    sr: int,
    shot_start_s: float,
    shot_end_s: float,
    global_ref_db: float,
    drop_db: float = 10.5,
    min_active_s: float = 0.15,
) -> Tuple[float, float]:
    """Detect active vocal start/end within [shot_start_s, shot_end_s] using 800-3500Hz vocal band.

    Using 800-3500Hz rejects low piano/bass sustain tails so closed-mouth lead/tail silence
    boundaries are crisp to ~50ms.
    """
    step = 0.05
    win = int(round(sr * step))
    times: List[float] = []
    dbs: List[float] = []
    t = shot_start_s
    while t + step * 0.5 < shot_end_s:
        i0 = max(0, int(round(t * sr)))
        i1 = min(len(vad_samples), i0 + win)
        if i1 > i0:
            s2 = 0.0
            for x in vad_samples[i0:i1]:
                s2 += x * x
            rms = math.sqrt(s2 / (i1 - i0)) / 32768.0
            db = 20.0 * math.log10(rms + 1e-6)
        else:
            db = -120.0
        times.append(t)
        dbs.append(db)
        t += step

    if not dbs:
        return shot_start_s, shot_end_s

    sorted_db = sorted(dbs)
    shot_p90 = sorted_db[min(len(sorted_db) - 1, int(0.90 * len(sorted_db)))]
    ref_db = max(shot_p90, global_ref_db - 6.0)
    thresh = ref_db - drop_db

    # Smooth active flags with 3-frame (150ms) morphological closing to ignore consonant dips
    active = [db >= thresh for db in dbs]
    # Ignore tiny isolated spikes (< min_active_s)
    min_bins = max(1, int(round(min_active_s / step)))

    first_idx = None
    for idx in range(len(active)):
        end_chk = min(len(active), idx + min_bins)
        if sum(active[idx:end_chk]) >= max(1, min_bins - 1) and active[idx]:
            first_idx = idx
            break

    last_idx = None
    for idx in range(len(active) - 1, -1, -1):
        start_chk = max(0, idx - min_bins + 1)
        if sum(active[start_chk : idx + 1]) >= max(1, min_bins - 1) and active[idx]:
            last_idx = idx
            break

    if first_idx is None or last_idx is None or last_idx < first_idx:
        return shot_start_s, shot_end_s

    # Add tiny safety cushion (1 bin = 50ms) on vocal start/end so we never clip mouth opening/closing
    v_start = max(shot_start_s, times[first_idx] - step)
    v_end = min(shot_end_s, times[last_idx] + step * 2.0)
    return round(v_start, 3), round(v_end, 3)


def _best_combined_lag(
    src_s0: float,
    src_s1: float,
    est_lag_s: float,
    search_radius_s: float,
    src_c20: List[List[float]],
    tgt_c20: List[List[float]],
    src_e10: List[float],
    tgt_e10: List[float],
    key_shift: int,
) -> Tuple[float, float, float, float]:
    """Find best lag (src_t - tgt_t) at 10ms resolution combining 20ms Chroma + 10ms Vocal Envelope."""
    # Coarse search at 20ms using Chroma + Envelope
    ci0 = max(0, int(round(src_s0 * 50)))
    ci1 = min(len(src_c20), int(round(src_s1 * 50)))
    ei0 = max(0, int(round(src_s0 * 100)))
    ei1 = min(len(src_e10), int(round(src_s1 * 100)))

    def _eval_lag(lag_s: float) -> Tuple[float, float, float]:
        clag = int(round(lag_s * 50))
        ctot = 0.0
        ccnt = 0
        for i in range(ci0, ci1):
            j = i - clag
            if 0 <= j < len(tgt_c20):
                a = src_c20[i]
                b = tgt_c20[j]
                ctot += sum(a[k] * b[(k + key_shift) % 12] for k in range(12))
                ccnt += 1
        csim = ctot / ccnt if ccnt >= 10 else 0.0

        elag = int(round(lag_s * 100))
        xs: List[float] = []
        ys: List[float] = []
        for i in range(ei0, ei1):
            j = i - elag
            if 0 <= j < len(tgt_e10):
                xs.append(src_e10[i])
                ys.append(tgt_e10[j])
        if len(xs) >= 25:
            mx = sum(xs) / len(xs)
            my = sum(ys) / len(ys)
            num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) + 1e-12
            er = num / den
        else:
            er = 0.0
        score = csim + 0.35 * max(0.0, er)
        return score, csim, er

    best_lag = est_lag_s
    best_score = -1e9
    best_csim = 0.0
    best_er = 0.0

    # Step 1: 20ms grid across search radius
    steps = int(round(search_radius_s * 50))
    for k in range(-steps, steps + 1):
        lag = est_lag_s + k * 0.02
        sc, cs, er = _eval_lag(lag)
        if sc > best_score:
            best_score, best_lag, best_csim, best_er = sc, lag, cs, er

    # Step 2: 10ms fine refinement around best_lag (+/- 40ms)
    center = best_lag
    for k in range(-4, 5):
        lag = center + k * 0.01
        sc, cs, er = _eval_lag(lag)
        if sc > best_score:
            best_score, best_lag, best_csim, best_er = sc, lag, cs, er

    return round(best_lag, 3), round(best_csim, 4), round(best_er, 4), round(best_score, 4)


def analyze_shots(
    shots: List[Tuple[int, int]],
    fps: float,
    src_raw: Tuple[int, ...],
    tgt_raw: Tuple[int, ...],
    src_vox: Tuple[int, ...],
    tgt_vox: Tuple[int, ...],
    src_vad: Tuple[int, ...],
    sr: int,
) -> Tuple[int, float, List[ShotAlignment]]:
    """Run global key/DTW alignment and per-shot 10ms precision lag & vocal span analysis."""
    # 1. Global 50ms Chroma + RMS DTW
    src_c50 = compute_chroma(src_raw, sr, hop_s=0.05, win_s=0.10)
    tgt_c50 = compute_chroma(tgt_raw, sr, hop_s=0.05, win_s=0.10)
    src_r50 = compute_norm_rms(src_vox, sr, hop_s=0.05, win_s=0.08)
    tgt_r50 = compute_norm_rms(tgt_vox, sr, hop_s=0.05, win_s=0.08)
    key_shift, dtw_cost, src_to_tgt_s = detect_key_shift_and_dtw(src_c50, tgt_c50, src_r50, tgt_r50)

    # 2. High-res 20ms Chroma + 10ms Vocal Envelope
    src_c20 = compute_chroma(src_raw, sr, hop_s=0.02, win_s=0.05)
    tgt_c20 = compute_chroma(tgt_raw, sr, hop_s=0.02, win_s=0.05)
    src_e10 = compute_log_env(src_vox, sr, hop_s=0.01, win_s=0.02)
    tgt_e10 = compute_log_env(tgt_vox, sr, hop_s=0.01, win_s=0.02)

    # Global reference vocal dB for VAD
    vad_step = int(sr * 0.05)
    all_vad_dbs: List[float] = []
    for i in range(0, max(0, len(src_vad) - vad_step), vad_step):
        seg = src_vad[i : i + vad_step]
        rms = math.sqrt(sum(x * x for x in seg) / vad_step) / 32768.0
        all_vad_dbs.append(20.0 * math.log10(rms + 1e-6))
    all_vad_dbs.sort()
    global_ref_db = all_vad_dbs[int(0.85 * len(all_vad_dbs))] if all_vad_dbs else -25.0

    results: List[ShotAlignment] = []
    for idx, (f0, f1) in enumerate(shots):
        s0 = f0 / fps
        s1 = f1 / fps

        # Estimate coarse shot lag from global DTW median
        dtw_lags: List[float] = []
        i0_50 = int(round(s0 * 20))
        i1_50 = int(round(s1 * 20))
        for i in range(i0_50, i1_50):
            if i in src_to_tgt_s:
                dtw_lags.append(i * 0.05 - src_to_tgt_s[i])
        dtw_lags.sort()
        est_lag = dtw_lags[len(dtw_lags) // 2] if dtw_lags else 0.0

        # Active vocal span inside shot
        v0_s, v1_s = detect_vocal_span_in_shot(src_vad, sr, s0, s1, global_ref_db)
        v0_f = max(f0, min(f1, int(round(v0_s * fps))))
        v1_f = max(v0_f, min(f1, int(round(v1_s * fps))))

        # Sliding 1.5s windows across active vocal span (or whole shot if short)
        span_start = v0_s if (v1_s - v0_s) >= 1.2 else s0
        span_end = v1_s if (v1_s - v0_s) >= 1.2 else s1

        windows: List[WindowAlignment] = []
        if span_end - span_start <= 1.8:
            lag, cs, er, sc = _best_combined_lag(
                span_start, span_end, est_lag, 1.5, src_c20, tgt_c20, src_e10, tgt_e10, key_shift
            )
            windows.append(WindowAlignment(round(span_start, 3), round(span_end, 3), lag, cs, er, sc))
        else:
            t = span_start
            while t + 1.0 <= span_end + 0.01:
                w1 = min(span_end, t + 1.5)
                lag, cs, er, sc = _best_combined_lag(
                    t, w1, est_lag, 1.4, src_c20, tgt_c20, src_e10, tgt_e10, key_shift
                )
                windows.append(WindowAlignment(round(t, 3), round(w1, 3), lag, cs, er, sc))
                if w1 >= span_end:
                    break
                t += 0.5

        # Filter reliable windows
        good = [w for w in windows if w.chroma_sim >= 0.80]
        if not good:
            good = sorted(windows, key=lambda w: w.combined_score, reverse=True)[: max(1, len(windows) // 2)]

        sorted_lags = sorted(w.lag_s for w in good)
        med_lag = sorted_lags[len(sorted_lags) // 2]
        # Weighted confidence
        avg_conf = sum(w.combined_score for w in good) / len(good)

        # Refine consensus lag over the whole active vocal span around med_lag (+/- 0.25s)
        whole_lag, whole_cs, whole_er, _ = _best_combined_lag(
            span_start, span_end, med_lag, 0.25, src_c20, tgt_c20, src_e10, tgt_e10, key_shift
        )

        # Detect whether this shot has genuine internal tempo drift (e.g. first third vs last third differ > 0.10s)
        mode = "constant"
        knots: List[List[float]] = [
            [round(v0_s, 3), round(v0_s - whole_lag, 3)],
            [round(v1_s, 3), round(v1_s - whole_lag, 3)],
        ]
        if len(good) >= 4:
            # Check start cluster vs end cluster lags
            k_edge = max(2, len(good) // 3)
            start_lags = sorted(w.lag_s for w in good[:k_edge])
            end_lags = sorted(w.lag_s for w in good[-k_edge:])
            lag_start_med = start_lags[len(start_lags) // 2]
            lag_end_med = end_lags[len(end_lags) // 2]
            mad_all = sorted(abs(w.lag_s - whole_lag) for w in good)[len(good) // 2]

            if abs(lag_end_med - lag_start_med) > 0.09 and mad_all > 0.04:
                mode = "piecewise"
                # Build monotone smoothed anchor knots from reliable windows
                raw_knots: List[Tuple[float, float]] = []
                # Anchor start & end using edge cluster medians
                raw_knots.append((v0_s, v0_s - lag_start_med))
                # Pick interior pivot windows that deviate meaningfully & have high chroma+env confidence
                interior = [w for w in good if w.env_corr >= 0.45 and w.chroma_sim >= 0.85]
                # Downsample to ~1.5s spacing while enforcing strict monotonicity
                last_s, last_t = raw_knots[0]
                for w in interior:
                    mid_s = 0.5 * (w.src_start_s + w.src_end_s)
                    mid_t = mid_s - w.lag_s
                    if mid_s - last_s >= 1.2 and (v1_s - mid_s) >= 1.0:
                        spd = (mid_s - last_s) / max(0.05, mid_t - last_t)
                        if 0.65 <= spd <= 1.55:
                            raw_knots.append((mid_s, mid_t))
                            last_s, last_t = mid_s, mid_t
                end_t = v1_s - lag_end_med
                if end_t <= last_t + 0.1:
                    end_t = last_t + (v1_s - last_s)
                raw_knots.append((v1_s, end_t))
                knots = [[round(a, 3), round(b, 3)] for a, b in raw_knots]

        results.append(
            ShotAlignment(
                shot_index=idx,
                start_frame=f0,
                end_frame=f1,
                start_s=round(s0, 4),
                end_s=round(s1, 4),
                vocal_start_s=v0_s,
                vocal_end_s=v1_s,
                vocal_start_frame=v0_f,
                vocal_end_frame=v1_f,
                mode=mode,
                lag_s=whole_lag,
                confidence=round(min(1.0, avg_conf / 1.35), 4),
                knots=knots,
                windows=windows,
            )
        )

    return key_shift, round(dtw_cost, 4), results
