# AGENTS.md — fake-video-forensics

> **Context file for AI agents (and humans) working on this repository.**
> Read this first. It contains the full state of the project, what was done, how to rebuild/deploy,
> and what remains. Last updated: 2026-12-17 by the GLM 5.3 Flash session that created this repo.

---

## 1. What this project is

A forensic case study: **is a 30-second X/Twitter video fake?** The video (rugby player interview,
`ssstwitter.com_1797523362935.mp4`) was analyzed end-to-end by an autonomous **GLM 5.3 Flash** agent
(model id `GLM-5.3-Flash`, mia-ai lab endpoint `glm53-flash-1dgx-mia`, EXL3 2.5bpw TensorFold,
**1× NVIDIA DGX Spark**) running inside the **pi coding-agent harness** (pi.dev).

**VERDICT: AI-generated** — a **Meta Muse Video 2** sample, posted by verified account
[@gokayfem](https://x.com/gokayfem/status/2133376479631143158) ("Creative Engineer @fal"):
> "Meta Muse Video 2 is a bit scary because it is too real!"

**The two user prompts that drove the whole session:**
1. `find out if this video is fake`
2. `look for other things in the video that can be off, the external evidence is not valid for me, video should prove itself`

Everything after prompt 2 (controls, the decisive fingerprint, the verdict) was the agent's own initiative.

---

## 2. The forensic finding (key numbers — do not lose these)

### Decisive fingerprint: frame-locked velocity alternation
Camera velocity between consecutive frames alternates **fast/slow in a strict period-2 rhythm locked to
frame parity** — measured with ORB feature matching (quality-independent) and phase correlation:

| Video | Lag-1..4 autocorr of velocity ratio | n | Reading |
|---|---|---|---|
| **Subject HD** (`hd.mp4`) | −0.59, +0.55, −0.53, +0.55 | 182 | strong period-2 alternation |
| **Subject SD** (user's file) | −0.63, +0.58, −0.55, +0.55 | 171 | identical — survives re-encode |
| Real handheld control (pigs, native fps) | −0.12 mean over 38 windows | 38 | none |
| Real handheld control (turkey, native fps) | −0.29 over 3 sparse windows | 3 | none |
| Real 30→24 fps resample simulation | −0.02, −0.01, 0.00, 0.00 | 252 | resampling does NOT create it |

Windowed (2 s motion windows): subject mean lag-1 ratio autocorr **−0.633 / −0.639** (21 windows, HD/SD),
controls −0.115 (38 windows). Per-frame ORB velocity by frame parity (subject HD, mod 4):
**5.84 / 6.91 / 5.82 / 6.76 px** — even frames systematically slower during motion.

**Physics interpretation:** motion is temporally smooth at ~12 fps; the 24 fps output contains synthetic
in-between frames landing slightly off the motion midpoint. This is the signature of a generative video
model temporally upsampling its output. No camera pipeline produces it; it survives re-encoding.

### Anomalies that were RULED OUT (critical methodology lesson)
These initially looked damning but **reappeared byte-identically in real-footage controls** transcoded
with the same x264 settings (Twitter-like: `libx264 -preset veryfast -b:v 2176k`):
- **Period-4 sharpness oscillation** (detrended Laplacian variance by frame index mod 4; subject SD spread
  16.9% vs control pigs 19.8% — control is *worse*) → x264 B-frame QP cycling artifact.
- **Strict MP4 `ctts` composition-offset cycle** `[1024, 2560, 1024, 0, 512, 2560, 1024, 0, …]` and GOP ≈72
  → fixed x264 B-frame reordering + standard Twitter 3 s keyframing.

**Never claim a fingerprint without running matched controls through the same encoder pipeline.**

### Supporting (weaker) evidence
- **Lip-sync (moderate confidence):** per-window peak audio↔mouth-motion lag scatters randomly (−6..+6
  frames, signs flip) instead of clustering at 0±1. Global lag-0 corr ≈ −0.02..−0.13 with body-motion frames
  excluded. Caveat: fixed ROI on a moving handheld shot.
- **Audio (non-discriminative):** organic — 22 pauses ≥150 ms with stable room tone (57–64 dB, flatness
  0.026–0.040), breath-like onsets 54/80, centroid 1928±959 Hz, dominant pitch ≈443 Hz, no splice clicks.
- **Visual (all clean):** no morphing, anatomy errors, seams; texture-boiling maps inconclusive due to
  handheld motion; hands/teeth/ears/bottle/fence all natural at 3× zoom.

### Metadata / provenance facts
- Snowflake status ID `2133376479631143158` → posted **2026-12-17 01:39:23.619 UTC** (epoch shift 1288834974657).
- fxtwitter API (`https://api.fxtwitter.com/i/status/<id>`) returns full tweet JSON incl. all video variants.
- File: 640×360, exactly 30.000 s, 24 fps CFR, H.264/AAC, libx264, "X-Qaptuur muxer", 512 tick deltas
  (timescale 12288/…), stss GOP [72,72,72,34,38,72,72,68,4,72,72].

---

## 3. Repository layout

```
AGENTS.md                      ← this file
README.md                      ← public-facing repo readme
index.html                     ← Pages home (tweet embed + disclaimer + hero + verdict)
investigation.html             ← 7-step story + Methods card (model, pi.dev harness, both prompts)
evidence.html                  ← all tables/numbers + links to scripts
about.html                     ← model/hardware, repo map, reproduction, attribution
conversation-1..6.html         ← FULL verbatim agent conversation (thinking traces collapsible)
assets/site.css                ← all styling (see §5 design system)
assets/og-card.png             ← 1200×630 social preview card (gen_og_card.py generates it)
pi-session-transcript-…​.md     ← 6.7 MB single-file transcript, images embedded (render_transcript.py)
analyze.py faces.py crops.py shimmer.py shimmer2.py flicker.py flicker2.py
cadence.py battery.py interpolate.py interpolation2.py period.py fpn.py
lipsync.py lip2.py lip3.py audiofx.py
build_site.py                  ← SITE GENERATOR — edit this, never hand-edit the HTML
render_transcript.py           ← session JSONL → Markdown transcript
gen_og_card.py                 ← og:image card generator (Pillow)
frames/ faces/ full/ hands/ teeth/ bottle/ fence/ sling/ edgeface/ cars/ bgperson/
audio.wav audio48.wav *.npy shimmer*.jpg roicheck_*.jpg
ctrl_turkey.mp4 ctrl_turkey_native.mp4 ctrl_pigs.mp4 ctrl_pigs_native.mp4
ctrl_30to24.mp4 tmp30.mp4 turkey.webm pigs.webm   ← controls (real footage, Wikimedia Commons)
requirements.txt .gitignore
```

**GUILTIN-EXCLUDED (intentionally NOT in the repo, per owner request — keep them gitignored):**
- `ssstwitter.com_1797523362935.mp4` (subject, SD) and `hd.mp4` (HD transcode of the same content).
  The original is referenced via the tweet link instead. Most scripts expect the SD file in repo root to re-run.

**Session log source (outside repo):** `~/.pi/agent/sessions/--Users-mt-Downloads-fakedetection--/2026-12-17T16-03-16-418Z_01a284be-5741-7673-a7b7-0656a2c23b14.jsonl`
(pi JSONL, v3 format: session/model_change/thinking_level_change/message entries; roles
system/user/assistant/toolResult; assistant content blocks = thinking|text|toolCall; toolResult blocks =
text|image base64 JPEG).

---

## 4. Build & deploy pipeline

```bash
# env
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# deps: numpy, opencv-python-headless, pillow, scipy, imageio-ffmpeg, markdown

# 1) regenerate transcript from the pi session log (edit SESSION path in script if session moved)
python3 render_transcript.py

# 2) regenerate ALL site pages from build_site.py (parses the session JSONL directly)
#    - conversation parts are split at ~25 assistant turns per page
#    - tool-result images are mapped to repo files when the read path exists, else extracted to assets/toolimages/
python3 build_site.py

# 3) regenerate the social card (only needed if branding changes)
.venv/bin/python gen_og_card.py

# 4) deploy = plain git push to main (GitHub Pages serves repo root, branch main, path /)
git add -A && git commit -m "…" && git push origin main
# Pages build status:
gh api repos/marcelotournier/fake-video-forensics/pages/builds/latest --jq .status
```

**Deploy facts:**
- Repo: `github.com/marcelotournier/fake-video-forensics` (public). Pages enabled via API
  (`gh api -X POST repos/…/pages -f source[branch]=main -f source[path]=/`).
- **The account has a custom domain configured:** Pages serves at `http://tournier.com.br/fake-video-forensics/`
  (github.io URL redirects there too). Both work; don't add a CNAME file.
- Commits are authored as `marcelotournier <15373278+marcelotournier@users.noreply.github.com>` (set repo-locally).
- `gh` CLI is authed as **marcelotournier** (active) — there is also a `marcelo-find-ai` account (inactive).

---

## 5. Design system (as specified by the owner — keep consistent)

- **Background:** near-white beige `#faf8f5`; panels `#fdfcff` / tint `#f4eefb`; lines `#e3dcf2`.
- **Palette: PURPLE tones** (NOT brown/terracotta anymore): accent `#8b5cf6`, dark `#6d28d9`,
  nav/footer deep purple `#3b2a5e`, ink `#2f2537`, soft ink `#675a7d`.
- **Fonts:** body = **Roboto**; **ALL titles/subtitles/headings = Comic Sans MS** with fallback stack
  `--font-head: "Comic Sans MS","Comic Neue","Chalkboard SE",cursive` (Comic Neue loaded from Google Fonts).
- Bootstrap 5.3.3 via jsdelivr. Layout: home + subpages (never one long LP). Collapsible
  `<details>` for thinking traces / tool calls / results. Emoji bullets (👤🤖🛠🧠🔧📥).
- Social meta: every page carries full OG + Twitter Card tags (`summary_large_image`) pointing at
  `https://marcelotournier.github.io/fake-video-forensics/assets/og-card.png` (absolute URL required).
- Home page order: **tweet embed → disclaimer → hero/verdict**.
  - Tweet embed: standard `blockquote.twitter-tweet` + `platform.twitter.com/widgets.js`.
  - Disclaimer (owner-mandated wording gist): owner is **not** a forensics or digital image/video expert;
    **all results came from the LLM**; treat as AI demonstration, verdict may be wrong.

---

## 6. Open issues / TODO (owner said they will finish this section)

- [ ] **X preview card caching:** if a previously-posted URL still shows no card, X caches ~7 days —
  post with `?v=2` cache-buster or re-submit via X Card Validator.
- [ ] Owner will finish/extend this AGENTS.md section — leave a placeholder for their notes below.
- [ ] Optional: add per-conversation-part permalinks/anchors for message IDs.
- [ ] Optional: images in conversation pages rely on repo paths; if assets move, re-run build_site.py
  (it falls back to extracting base64 from the session log).
- [ ] Optional: CI (GitHub Action) to run render_transcript.py + build_site.py on push and fail on drift.
- [ ] `gh repo view --json diskUsage` showed "0 KB" — cosmetic gh CLI quirk, repo is fine (~90 MB with controls).

**Owner notes (unfinished section — fill in here):**

---

## 7. Conventions & guardrails for future agents

1. **Never commit the video files** (`ssstwitter.com_1797523362935.mp4`, `hd.mp4`) — owner explicitly
   excluded them; they're in `.gitignore`. If you need them locally, fetch from the tweet.
2. **Edit `build_site.py`, not the HTML.** All pages are generated; hand-edits get overwritten.
3. Re-run `render_transcript.py` **before** `build_site.py` on content changes — the transcript .md is
   both a repo artifact and linked from the site.
4. Keep numbers in `evidence.html` in sync with §2 above; if re-running analysis, update both.
5. `session stats` on `about.html` are computed dynamically from the JSONL — no manual updates needed.
6. Bash tool quirk noted in-session: `paste` is `/usr/bin/paste`; also homebrew python is
   externally-managed — always use `.venv/bin/python`.
7. The subject video's actual content (frames etc.) is fine to display — only the video *files* are excluded.
8. License/attribution: controls are Wikimedia Commons (turkey/pig farm handheld footage); cite on
   `about.html`. Site deps: Bootstrap (MIT), Roboto/Comic Neue (OFL/Apache).
