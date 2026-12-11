---
name: lipsync-retime
description: >-
  Shot-aware, non-destructive audio-driven video retiming for lip-sync alignment.
  Use when the user asks to replace a video's audio track (e.g., AI MV / Seedance / 即梦
  video swapped back to studio original song or clean vocal) while keeping lip movements
  synced via piecewise speed adjustment / slow-motion / trimming without repainting pixels.
---

# lipsync-retime — 无损音画对口型时间重映射技能

用于将 AI 生成视频（如即梦 / Seedance / Kling 出的唱歌或表演视频）的原音轨替换为**同曲/同词的高音质原声或干声**，通过**镜头感知分段变速 + 锁帧渲染 + 多模态视觉质检闭环**实现毫秒级对口型，**一像素不重绘**（天然支持猫狗宠物、特写毛发泪珠、电影胶片质感，无需 GPU）。

## 适用边界（先核对再执行）
- ✅ **适用**：目标音频与源视频原声为**同一首歌/同一段词**（允许不同编曲、不同音色、不同移调、镜头间气口漂移）。
- ❌ **不适用**：歌词/台词完全不同（如中译英配音）或源视频完全静音无参考音轨。遇到不适用场景时直接向用户说明边界。

## 依赖工具
本技能调用已安装的本地 CLI 工具 `lipsync-retime`（仓库位于 `E:\AI编程\lipsync-retime`）。若命令不可用，可通过 `python -m lipsync_retime` 或 `pip install --no-deps -e "E:\AI编程\lipsync-retime"` 恢复。

---

## 标准 5 步执行闭环（脚本算初稿 + AI 导演把关）

### Step 1：路径与工作区准备
- 如果源视频位于当前工作区之外，先用最小单命令将其复制到临时工作目录（如会话 `scratch/`）或确认读取权限，其余处理全部在工作目录完成。
- 准备独立工作目录 `workdir`（存放 `analysis.json`、`plan.json`、`verify/` 质检图）。

### Step 2：分析与初版规划（`analyze` + `plan`）
```powershell
lipsync-retime analyze "<source_video>" "<target_audio>" -o "<workdir>"
lipsync-retime plan "<workdir>" --tail-mode keep --max-tail 1.0
```
- 默认 `--tail-mode keep`：若视频结尾在目标音频结束后仍有珍贵尾戏（如慢眨眼、眼神定格），自动保留并给音频尾段加 `0.20s` 柔顺淡出；仅当用户明确要求严格截齐音频时长时改为 `--tail-mode strict`。

### Step 3：导演审片与 `plan.json` 精修（关键增值环节！）
**不要跳过审阅直接交货！** 读取 `<workdir>/plan.json` 与 `<workdir>/verify/spec_shot_*.png`，重点检查 4 条导演铁律：
1. **频谱垂直对齐自检**：打开 `spec_shot_*.png`，确认辅音竖条（`s/sh/ch/t/k`）在上下两轨垂直对齐；若某镜明显偏移超过 `±40ms` 或内部存在未分段漂移，手动校正 `plan.json` 对应段的帧范围。
2. **特写唱段锁 `1.000x`**：凡有清晰嘴部特写的唱段，尽量保持 `src_frames == tgt_frames`（`speed = 1.000`、`optical_flow = false`），避免口型或表情失真。
3. **快速运动禁光流（防重影）**：查看 `plan.json` 中的 `warnings`：
   - 若出现 `slows to X.XXx on high-motion frames (p95=...)`（例如抬手、挥动手指、快速转头），**优先把慢动作时间差挪给相邻静态镜头/静默气口**（编辑 `plan.json` 调整相邻两段的 `tgt_end_frame`/`tgt_start_frame`），让高运动起势段恢复 `1.000x` 原始高清帧！
4. **切点不截断核心动作**：压缩过场时间时，优先裁掉前一镜闭嘴后的静止死帧，尽量保住下一镜开头的标志性动作（如抬手、抬爪、回头）。

### Step 4：锁帧渲染与生成质检包（`render` + `verify`）
```powershell
lipsync-retime render "<workdir>" -o "<output_mp4>" --crf 15
lipsync-retime verify "<workdir>" "<output_mp4>"
```
- `render` 会自动断言输出视频的实际硬切帧号与 `plan.json` 预期切点帧号一致，**要求 `max_cut_frame_error == 0`**。

### Step 5：多模态终检验收（必做）
使用 `read_file` 亲自查验以下 3 类产物后再向用户交付：
1. `<workdir>/verify/report.md`：核对每段倍率、切点误差（必须为 `0` 帧）和告警清空情况；
2. `<workdir>/verify/verify_cuts.jpg`：确认每一行都是干净的「前 3 帧 | 后 3 帧」，**零单帧闪帧**；
3. `<workdir>/verify/verify_optflow_*.jpg`：确认所有开启光流的慢动作段**无手指重影、无毛发畸变**；
4. 直接用 `read_file` 回看成片 `<output_mp4>`：音画同步确认高潮特写口型与尾音淡出/尾戏自然。

若发现任意瑕疵（光流糊影、口型早晚超过 2 帧、切点闪帧），直接微调 `<workdir>/plan.json` 后重跑 `render` + `verify`（无需重跑 `analyze`），直到全部通过再交付。

---

## 交付清单规范
向用户交付时提供：
- 成片可点击路径链接 + 规格（分辨率、帧率、时长）；
- 简明逐镜调速摘要表（标明哪些唱段锁死 `1.000x`、哪些气口做了光流/裁帧）；
- 验收结论（切点 0 帧误差、光流无畸变、是否保留尾戏）以及可随时切换 `--tail-mode strict` 或 `.mov` 格式的提示。
