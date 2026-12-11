# lipsync-retime

**Shot-aware, non-destructive audio-driven video retiming for lip-sync alignment.**  
**镜头感知的无损音画时间重映射工具 —— 专为 AI 视频（即梦 / Seedance / Kling 等）替换高音质原声对口型打造。**

---

## Why `lipsync-retime`? / 为什么需要它？

Mainstream open-source lip-sync models (`LatentSync`, `MuseTalk`, `Wav2Lip`) **repaint mouth pixels** using human face detectors. They struggle or fail completely on:
- **Animals / pets / stylized characters** (e.g., singing cats, 3D, anime)
- **Cinematic close-ups** (film grain, whiskers, falling teardrops, dramatic lighting)
- **Low-resource / CPU-only machines**

When an AI video generator (like Seedance / 即梦) outputs a video whose lip movements already sync to its own re-sung/re-arranged reference audio—and you want to swap in the **original studio track / clean vocal**—you don't need to redraw a single pixel.

`lipsync-retime` solves this **non-destructively** with **zero GPU and zero pixel repainting**:
1. **Hard-Cut & Localized Motion Analysis** — Detects exact shot cuts and top-5% localized pixel motion (`p95`) to distinguish calm scenes (safe for optical-flow slow-mo) from fast gestures like rising hands/fingers (optical flow disabled to prevent ghosting).
2. **Transposition-Invariant Dual-Track Alignment** — Pure Python 12-bin Chroma (auto-detecting 0–11 semitone key shifts) + banded DTW + 10ms vocal-bandpass energy correlation + 600–3500Hz vocal presence VAD.
3. **Director Retiming Solver (`plan.json`)** — Locks active singing/close-up spans at **`1.000x` untouched original frames**, absorbing inter-shot timing deltas inside closed-mouth silent pauses (trimming dead-air tails or applying calm optical-flow slow-mo) and optionally preserving ending emotional holds / slow blinks.
4. **Frame-Exact Zero-Drift Rendering** — Uses `trim=start_frame:end_frame` + `setpts=N/(FPS*TB)` + `tpad` guards so rendered hard cuts hit expected frames with **0-frame error**.
5. **Visual QA Pack (`verify`)** — Automatically outputs stacked source-vs-target spectrograms, 3-before/3-after cut-boundary strips, optical-flow frame sheets, and `report.md`.

---

## Scope / 适用边界

- **Ideal for**: Replacing audio with the **same song/lyrics/lines** (original studio audio vs AI re-singing, clean vocal vs accompanied mix, ADR dubbing, pets/animals/humans/3D/anime).
- **Not for**: Completely different lyrics/languages (e.g. dubbing Chinese speech to English) or completely silent source videos with no reference audio track.

---

## Installation / 安装

Requires **Python 3.9+** only (bundles FFmpeg via `imageio-ffmpeg`; no PyTorch, no GPU, no OpenCV required):

```bash
git clone https://github.com/Starry-Blood/lipsync-retime.git
cd lipsync-retime
pip install -e .
```

---

## Quick Start / 快速使用

### 1. One-shot pipeline / 一键全自动出片
```bash
lipsync-retime run source_video.mov target_audio.mp3 -o synced_output.mp4
```

### 2. Step-by-step director workflow / 分步精修工作流（推荐）
```bash
# Step 1: Analyze cuts, localized motion, key shift & 10ms per-shot lags + spectrograms
lipsync-retime analyze source_video.mov target_audio.mp3 -o ./work

# Step 2: Solve editable director retiming plan (inspect or tweak ./work/plan.json)
lipsync-retime plan ./work --tail-mode keep --max-tail 1.0

# Step 3: Frame-exact render + automatic cut-frame assertion
lipsync-retime render ./work -o synced_output.mp4 --crf 15

# Step 4: Generate cut-boundary strip, optical-flow contact sheets, and report.md
lipsync-retime verify ./work synced_output.mp4
```

### Key Options / 常用参数
- `--tail-mode keep|strict`: `keep` (default) preserves trailing expression/blink frames past target audio end with a gentle `0.20s` audio fade-out; `strict` matches output duration strictly to the target audio.
- `--max-tail 1.0`: Max seconds of ending tail hold to keep in `keep` mode.
- `--min-slowmo 0.40`: Slowest allowed optical-flow speed ratio for breath expansion.
- `--max-lead-speed 1.50`: Max gentle speedup for incoming opening gestures when compressing gaps.
- `--scene-threshold 0.25`: FFmpeg scene-change threshold for hard-cut detection.

---

## Antigravity Skill Integration / Agent Skill 集成

This repository ships an Antigravity Skill at [`skills/lipsync-retime/SKILL.md`](skills/lipsync-retime/SKILL.md), combining the deterministic CLI engine with multimodal visual inspection (catching subtle finger ghosting, verifying close-up mouth peaks, and refining `plan.json` when needed).

Copy `skills/lipsync-retime/` into your project's `.agents/skills/` (or `~/.gemini/config/skills/` for global use).

---

## License

MIT License © 2026 [Starry-Blood](https://github.com/Starry-Blood)
