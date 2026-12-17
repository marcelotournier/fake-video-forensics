# Is this video fake? — AI video forensics case study

**Verdict: AI-generated.** A 30-second clip posted to X as
[_"Meta Muse Video 2 is a bit scary because it is too real!"_](https://x.com/gokayfem/status/2133376479631143158)
(@gokayfem) was dissected frame-by-frame by an autonomous **GLM 5.3 Flash** agent
(mia-ai lab · `GLM-5.3-Flash` EXL3 2.5bpw TensorFold, 1× NVIDIA DGX Spark) running the pi coding agent.

**📖 Read the full case study:** <https://marcelotournier.github.io/fake-video-forensics/>

## TL;DR of the forensic finding

Every classic deepfake tell was absent — no morphing, no anatomy errors, natural skin, believable audio.
The proof is in the **temporal microstructure**: camera velocity alternates fast/slow in a strict period-2
rhythm locked to frame parity (ORB-based lag-1 velocity-ratio autocorrelation ≈ **−0.6**, vs ≈ 0 for real
footage through the identical encoder pipeline). That is the fingerprint of motion sampled at ~12 fps with
synthetic interpolated in-between frames — a generative video model temporally upsampled to 24 fps.
It survives re-encoding (identical in both Twitter transcodes) and cannot be produced by any camera pipeline.

Two other candidate anomalies (period-4 sharpness oscillation, rigid MP4 `ctts` composition-offset cycle)
were **excluded** because they reappeared byte-identically in real-footage controls transcoded with the same
x264 settings — they're encoder behavior, not evidence.

## Site pages

| Page | Content |
|---|---|
| [`index.html`](https://marcelotournier.github.io/fake-video-forensics/) | Home — verdict, summary, reference to the source tweet |
| `investigation.html` | The step-by-step story of the analysis |
| `evidence.html` | All numbers: velocity battery, controls, container forensics, lip-sync, audio |
| `conversation-1.html` … `conversation-6.html` | **The complete verbatim agent conversation**, including every thinking trace, tool call and tool result |
| `about.html` | Model/hardware details, repo map, reproduction, attribution |

## Repository contents

- **Scripts** — the full analysis pipeline:
  - `analyze.py`, `faces.py`, `crops.py`, `shimmer.py`, `shimmer2.py`, `flicker.py`, `flicker2.py` — frame/face extraction, texture-shimmer mapping
  - `cadence.py`, `battery.py`, `interpolate.py`, `interpolation2.py`, `period.py`, `fpn.py` — motion cadence, ORB/phase velocity battery, MP4 container forensics, sharpness periodicity
  - `lipsync.py`, `lip2.py`, `lip3.py`, `audiofx.py` — lip-sync correlation and audio forensics
  - `render_transcript.py`, `build_site.py` — transcript renderer and this site's generator
- **Artifacts** — `frames/`, `faces/`, `full/`, `hands/`, `teeth/`, `bottle/`, `fence/`, `sling/`, `edgeface/`, `cars/`, `bgperson/` (extracted frames & zoom crops), `audio.wav` / `audio48.wav`, `*.npy` numeric artifacts, `shimmer*.jpg` / `roicheck_*.jpg` heatmaps
- **Controls** — real handheld footage from Wikimedia Commons (turkey farm, pig farm) transcoded with Twitter-like x264 settings (`ctrl_*.mp4`, `turkey.webm`, `pigs.webm`), plus the 30→24 fps resample simulation (`ctrl_30to24.mp4`, `tmp30.mp4`)
- **Transcript** — `pi-session-transcript-2026-12-17-fake-video-analysis.md`: the whole session verbatim, thinking traces included, images embedded (~6.5 MB)

### Deliberately excluded

- **The video files themselves** (`ssstwitter.com_1797523362935.mp4` and its HD variant `hd.mp4`) — excluded at
  the repository owner's request; watch the original at the tweet link above. Most scripts expect the SD file in
  the repo root if you want to re-run the analysis.

## Reproduce

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# fetch the video from https://x.com/gokayfem/status/2133376479631143158
# save it as ssstwitter.com_1797523362935.mp4 in the repo root, then run the scripts
```

## Attribution

- Source video: X post by [@gokayfem](https://x.com/gokayfem/status/2133376479631143158) — a **Meta Muse Video 2** generation.
- Real-footage controls: Wikimedia Commons — *"Numurkah turkey farm- complete handheld footage"* and *"Calivil pig breeder facility handheld footage - November 2023"* (free licenses).
- Analysis performed by GLM 5.3 Flash (mia-ai lab) on a single NVIDIA DGX Spark, pi coding agent.
- Site: Bootstrap 5 (MIT) · fonts Fraunces & Nunito Sans (SIL OFL).
