#!/usr/bin/env python3
"""Build the GitHub Pages site for the fake-video forensics case study.

Reads the pi session JSONL and generates:
  index.html, investigation.html, evidence.html, about.html,
  conversation-1..N.html, assets/site.css
"""
import json, math, os, html, re, urllib.parse
import markdown as md

SESSION = "/Users/mt/.pi/agent/sessions/--Users-mt-Downloads-fakedetection--/2026-12-17T16-03-16-418Z_01a284be-5741-7673-a7b7-0656a2c23b14.jsonl"
CWD = "/Users/mt/Downloads/fakedetection"
REPO = "https://github.com/marcelotournier/fake-video-forensics"
SITE = "https://marcelotournier.github.io/fake-video-forensics/"
TWEET = "https://x.com/gokayfem/status/2133376479631143158"
TRANSCRIPT_MD = "pi-session-transcript-2026-12-17-fake-video-analysis.md"

with open(SESSION) as f:
    entries = [json.loads(l) for l in f]

# ---------- parse messages ----------
calls = {}          # toolCallId -> (name, args)
items = []          # rendered conversation items
sys_entry = None
for e in entries:
    if e["type"] == "session":
        sys_entry = e
        continue
    if e["type"] != "message":
        continue
    m = e["message"]
    role = m["role"]
    ts = e.get("timestamp", "")
    content = m.get("content")
    if role == "system":
        items.append({"kind": "system", "ts": ts, "content": content})
        continue
    if role == "user":
        texts = [b["text"] for b in content if b.get("type") == "text"] if isinstance(content, list) else [str(content)]
        items.append({"kind": "user", "ts": ts, "text": "\n\n".join(texts)})
        continue
    if role == "assistant":
        blocks = content if isinstance(content, list) else [{"type": "text", "text": str(content)}]
        for b in blocks:
            if b.get("type") == "toolCall":
                calls[b["id"]] = (b.get("name", "?"), b.get("arguments", {}))
        items.append({"kind": "assistant", "ts": ts, "model": m.get("model", "?"),
                      "usage": m.get("usage", {}), "blocks": blocks})
        continue
    if role == "toolResult":
        name = m.get("toolName", "?")
        call = calls.get(m.get("toolCallId"), (name, {}))
        items.append({"kind": "tool", "ts": ts, "tool": name, "args": call[1],
                      "isError": m.get("isError", False), "duration": m.get("durationMs", ""),
                      "content": content})

# dynamic session stats
n_assistant = sum(1 for it in items if it["kind"] == "assistant")
n_calls = sum(sum(1 for b in it["blocks"] if b.get("type") == "toolCall") for it in items if it["kind"] == "assistant")
n_think = sum(sum(1 for b in it["blocks"] if b.get("type") == "thinking") for it in items if it["kind"] == "assistant")
n_imgs = sum(sum(1 for b in (it["content"] if isinstance(it["content"], list) else []) if b.get("type") == "image") for it in items if it["kind"] == "tool")
n_entries = len(entries)

img_seq = [0]
def img_src(it):
    """Resolve a tool-result image block to a repo-relative URL."""
    if it["tool"] == "read":
        p = it["args"].get("path", "")
        if p.startswith(CWD):
            rel = os.path.relpath(p, CWD)
            if os.path.exists(os.path.join(CWD, rel)):
                return urllib.parse.quote(rel)
    img_seq[0] += 1
    return None  # caller extracts base64

def esc(s): return html.escape(str(s))

def render_item(it, part_assets):
    out = []
    k = it["kind"]
    t = it["ts"][:19].replace("T", " ") if it["ts"] else ""
    if k == "system":
        secs = it["content"].get("sections", {}) if isinstance(it["content"], dict) else {"prompt": str(it["content"])}
        body = "\n\n".join(f"### {k2}\n\n{v}" for k2, v in secs.items())
        out.append('<div class="msg msg-system"><div class="msg-head">⚙️ System prompt</div>'
                   f'<details><summary>show full system prompt</summary><pre class="code">{esc(body)}</pre></details></div>')
    elif k == "user":
        body = md.markdown(it["text"], extensions=["tables"])
        out.append(f'<div class="msg msg-user" id="m-{t}"><div class="msg-head">👤 User <span class="mtime">{t}</span></div><div class="msg-body">{body}</div></div>')
    elif k == "assistant":
        meta = f'{t} · {esc(it["model"])} · {it["usage"].get("output", "?")} out tokens'
        inner = []
        for b in it["blocks"]:
            bt = b.get("type")
            if bt == "thinking":
                inner.append('<details class="think"><summary>🧠 Thinking trace <span class="hint">(click to expand)</span></summary>'
                             f'<pre class="code think-pre">{esc(b["thinking"])}</pre></details>')
            elif bt == "text":
                inner.append('<div class="msg-body">' + md.markdown(b["text"], extensions=["tables"]) + '</div>')
            elif bt == "toolCall":
                args = json.dumps(b.get("arguments", {}), indent=2, ensure_ascii=False)
                inner.append(f'<details class="toolcall"><summary>🔧 Tool call — <code>{esc(b.get("name"))}</code></summary>'
                             f'<pre class="code">{esc(args)}</pre></details>')
        out.append(f'<div class="msg msg-assistant"><div class="msg-head">🤖 Assistant <span class="mtime">{meta}</span></div>{"".join(inner)}</div>')
    elif k == "tool":
        err = " err" if it["isError"] else ""
        texts, images = [], []
        c = it["content"]
        if isinstance(c, list):
            for b in c:
                if b.get("type") == "text":
                    texts.append(b["text"])
                elif b.get("type") == "image":
                    src = img_src(it)
                    if src is None:
                        img_seq[0] += 1
                        fn = f"assets/toolimages/toolimg-{img_seq[0]:03d}.jpg"
                        os.makedirs(os.path.join(CWD, "assets/toolimages"), exist_ok=True)
                        import base64
                        with open(os.path.join(CWD, fn), "wb") as fh:
                            fh.write(base64.b64decode(b["data"]))
                        src = fn
                    images.append(f'<img class="toolimg" loading="lazy" src="{src}" alt="tool result image">')
        joined = "\n".join(texts)
        preview = joined.strip().splitlines()[0][:110] if joined.strip() else "(no text output)"
        inner = f'<details class="toolresult{err}"><summary>📥 Result — <code>{esc(it["tool"])}</code> <span class="hint">{esc(preview)}</span></summary><pre class="code">{esc(joined)}</pre></details>'
        for im in images:
            inner += im
        out.append(f'<div class="msg msg-tool"><div class="msg-head">🛠 Tool <span class="mtime">{t} · {it["duration"]} ms</span></div>{inner}</div>')
    return "".join(out)

# ---------- split into parts ----------
parts, cur, count = [], [], 0
for it in items:
    if count >= 25 and it["kind"] in ("user", "assistant") and cur:
        parts.append(cur); cur, count = [], 0
    if count >= 45:
        parts.append(cur); cur, count = [], 0
    cur.append(it)
    if it["kind"] == "assistant":
        count += 1
if cur:
    parts.append(cur)

nparts = len(parts)
os.makedirs(os.path.join(CWD, "assets"), exist_ok=True)

# ---------- shared chrome ----------
def navbar(active):
    def a(k, href, label):
        cls = "active" if k == active else ""
        return f'<li class="nav-item"><a class="nav-link {cls}" href="{href}">{label}</a></li>'
    return f'''<nav class="navbar navbar-expand-md navbar-dark site-nav">
  <div class="container">
    <a class="navbar-brand brand" href="index.html">🎞 Is this video fake?</a>
    <button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#nav">
      <span class="navbar-toggler-icon"></span></button>
    <div class="collapse navbar-collapse" id="nav">
      <ul class="navbar-nav ms-auto">
        {a("index", "index.html", "Home")}
        {a("investigation", "investigation.html", "Investigation")}
        {a("evidence", "evidence.html", "Evidence")}
        {a("conversation", "conversation-1.html", "Conversation")}
        {a("about", "about.html", "About &amp; Repo")}
        <li class="nav-item"><a class="nav-link nav-repo" href="{REPO}" target="_blank">⭐ GitHub repo</a></li>
      </ul>
    </div>
  </div>
</nav>'''

def footer():
    return f'''<footer class="site-footer">
  <div class="container">
    <p>Forensic case study produced by an autonomous <strong>GLM 5.3 Flash</strong> agent (mia-ai lab · GLM-5.3-Flash EXL3 2.5bpw TensorFold, 1× NVIDIA DGX Spark) running the pi coding agent.</p>
    <p>Source video reference: <a href="{TWEET}" target="_blank">x.com/gokayfem/status/2133376479631143158</a> · Code &amp; artifacts: <a href="{REPO}" target="_blank">github.com/marcelotournier/fake-video-forensics</a></p>
    <p class="small">The video files themselves are intentionally excluded from this repository. Frames and crops shown are analysis derivatives.</p>
  </div>
</footer>'''

def page(title, desc, active, content, extra_head=""):
    og_url = SITE.rstrip("/")
    og_img = og_url + "/assets/og-card.png"
    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{desc}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="Is this video fake? — AI video forensics">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{desc}">
<meta property="og:url" content="{og_url}">
<meta property="og:image" content="{og_img}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{title}">
<meta name="twitter:description" content="{desc}">
<meta name="twitter:image" content="{og_img}">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Ctext y='.9em' font-size='90'%3E%F0%9F%8E%9E%3C/text%3E%3C/svg%3E">
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&family=Comic+Neue:wght@400;700&display=swap" rel="stylesheet">
<link href="assets/site.css" rel="stylesheet">
{extra_head}
</head>
<body>
{navbar(active)}
<main class="container main">{content}</main>
{footer()}
<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>'''

# ---------- conversation pages ----------
for pi, part in enumerate(parts, 1):
    body = ['<div class="pagehead"><h1>Full agent conversation</h1>'
            f'<p class="lead">Part {pi} of {nparts} — verbatim pi session log, including every thinking trace, '
            'tool call and tool result. Thinking traces and tool I/O are collapsed; click to expand.</p>'
            '<p class="small">Rendered from the session JSONL by <code>render_transcript.py</code> / <code>build_site.py</code>. '
            f'A single-file Markdown version with embedded images is available: <a href="{TRANSCRIPT_MD}">download full transcript (.md)</a>.</p></div>']
    body.append(render_item(it, part) if False else "")  # placeholder, real loop below
    body = body[:1]
    for it in part:
        body.append(render_item(it, part))
    nav = ['<nav class="partnav">']
    if pi > 1:
        nav.append(f'<a class="btn btn-outline-warm" href="conversation-{pi-1}.html">← Part {pi-1}</a>')
    nav.append(f'<span class="partpos">Part {pi} / {nparts}</span>')
    if pi < nparts:
        nav.append(f'<a class="btn btn-warm" href="conversation-{pi+1}.html">Part {pi+1} →</a>')
    nav.append('</nav>')
    t0 = part[0]["ts"][:16].replace("T", " ") if part[0]["ts"] else ""
    t1 = part[-1]["ts"][:16].replace("T", " ") if part[-1]["ts"] else ""
    htmlout = page(f"Conversation part {pi} — fake video forensics",
                   f"Verbatim agent conversation, part {pi} of {nparts} ({t0} → {t1}). Thinking traces included.",
                   "conversation", "".join(body) + "".join(nav))
    with open(os.path.join(CWD, f"conversation-{pi}.html"), "w") as f:
        f.write(htmlout)
print(f"conversation parts: {nparts}")

# ---------- index ----------
tweet_embed = f'''
<div class="tweet-embed-wrap">
  <blockquote class="twitter-tweet" data-dnt="true">
    <p lang="en" dir="ltr">Meta Muse Video 2 is a bit scary because it is too real!
      <a href="https://t.co/U6MPXgCdAT">pic.twitter.com/U6MPXgCdAT</a></p>
    <p>&mdash; gokaygokay (@gokayfem)
      <a href="{TWEET}?ref_src=twsrc%5Etfw">December 17, 2026</a></p>
  </blockquote>
  <script async src="https://platform.twitter.com/widgets.js" charset="utf-8"></script>
</div>
'''

disclaimer = '''
<div class="disclaimer">
  <div class="d-title">⚠️ Disclaimer</div>
  <p><strong>I am not a forensics, digital image or video expert.</strong> I have no professional background in media
  forensics and I am not qualified to perform, review or validate this kind of analysis. Every test, number, image and
  conclusion on this site was produced by an <strong>AI language model</strong> (GLM 5.3 Flash, running autonomously
  inside the pi coding-agent harness) — not by a human expert.</p>
  <p class="mb-0">Please treat everything here as an <strong>AI-generated demonstration</strong>, not as professional
  forensic opinion. The AI's verdict may be wrong; the AI's own control experiments, reasoning and full session are
  published on this site so you can judge it yourself.</p>
</div>
'''

index_content = f'''
<div class="hero">
  <p class="eyebrow">AI video forensics · case study · {{date}}</p>
  <h1>Is this video fake?</h1>
  <p class="lead">A 30-second clip of a rugby player being interviewed looked — to every visual check —
  like genuine handheld camera footage. An autonomous <strong>GLM 5.3 Flash</strong> agent
  (mia-ai lab · EXL3 2.5bpw TensorFold · 1× NVIDIA DGX Spark) dissected it frame by frame and found
  the machine inside.</p>
  <div class="verdict-banner">
    <span class="verdict-tag">VERDICT</span>
    <span class="verdict-text">AI-GENERATED — a Meta Muse Video 2 sample</span>
  </div>
</div>

<div class="row g-4 mt-1">
  <div class="col-md-7">
    <div class="card soft">
      <div class="card-body">
        <h2 class="h5 card-title">📎 The video under investigation</h2>
        <p>Downloaded from X/Twitter as <code>ssstwitter.com_1797523362935.mp4</code> (640×360, 30.000&nbsp;s, H.264/AAC).
        The original post — by the verified account <strong>@gokayfem</strong> (“Creative Engineer @fal”) — says it outright:</p>
        <blockquote class="tweetquote">“Meta Muse Video 2 is a bit scary because it is too real!”</blockquote>
        <p class="mb-1">🔗 Reference link: <a href="{TWEET}" target="_blank">x.com/gokayfem/status/2133376479631143158</a></p>
        <p class="small mb-0">Per the repository owner's request, the video files are <strong>not</strong> included in this repo —
        watch them at the source link. All analysis derivatives (frames, crops, statistics, scripts) are included.</p>
      </div>
    </div>
  </div>
  <div class="col-md-5">
    <div class="card soft">
      <div class="card-body">
        <h2 class="h5 card-title">🧪 Why it was hard</h2>
        <p class="mb-2">Every classic deepfake tell was <em>absent</em>: no morphing, no anatomy errors, natural skin texture,
        believable audio, organic speech pauses. The poster's point was exactly that — “too real”.</p>
        <p class="mb-0">The proof came from the video's <strong>temporal microstructure</strong>: its motion is sampled at
        roughly half the output frame rate, with synthetic in-between frames — a fingerprint no camera pipeline produces,
        verified against real-footage controls through the identical encoder pipeline.</p>
      </div>
    </div>
  </div>
</div>

<h2 class="section-title mt-5">Explore the case</h2>
<div class="row g-4">
  <div class="col-md-4"><div class="card soft h-100"><div class="card-body">
    <h3 class="h6 card-title">🕵️ Investigation story</h3>
    <p class="small">How the agent went from metadata to frame inspection to provenance to the decisive motion test — step by step.</p>
    <a class="btn btn-warm btn-sm" href="investigation.html">Read the story</a>
  </div></div></div>
  <div class="col-md-4"><div class="card soft h-100"><div class="card-body">
    <h3 class="h6 card-title">📈 Technical evidence</h3>
    <p class="small">Velocity-alternation statistics, control experiments, container forensics, lip-sync and audio analysis — all numbers, all scripts.</p>
    <a class="btn btn-warm btn-sm" href="evidence.html">See the evidence</a>
  </div></div></div>
  <div class="col-md-4"><div class="card soft h-100"><div class="card-body">
    <h3 class="h6 card-title">💬 Full conversation</h3>
    <p class="small">The complete agent session — every thought, command and result — rendered verbatim across {nparts} pages.</p>
    <a class="btn btn-warm btn-sm" href="conversation-1.html">Start at part 1</a>
  </div></div></div>
</div>

<h2 class="section-title mt-5">Frames from the analysis</h2>
<p class="small">Extracted during the session — visually indistinguishable from real footage. The fake reveals itself in timing, not in pixels.</p>
<div class="row g-3">
  <div class="col-md-4"><figure class="frame-fig"><img src="full/full_0300.jpg" class="img-fluid rounded" loading="lazy" alt="frame t=12.5s"><figcaption>Frame t≈12.5&nbsp;s — interview shot, clean detail</figcaption></figure></div>
  <div class="col-md-4"><figure class="frame-fig"><img src="full/full_0600.jpg" class="img-fluid rounded" loading="lazy" alt="frame t=25s"><figcaption>Frame t≈25&nbsp;s — laughing shot, natural teeth &amp; skin</figcaption></figure></div>
  <div class="col-md-4"><figure class="frame-fig"><img src="full/full_0540.jpg" class="img-fluid rounded" loading="lazy" alt="frame t=22.5s"><figcaption>Frame t≈22.5&nbsp;s — background characters, no morphing</figcaption></figure></div>
</div>
'''.replace("{date}", "December 17, 2026").replace("{{date}}", "December 17, 2026")

index_content = tweet_embed + disclaimer + index_content

with open(os.path.join(CWD, "index.html"), "w") as f:
    f.write(page("Is this video fake? — AI video forensics case study",
                 "Forensic analysis of a Meta Muse Video 2 AI-generated video by a GLM 5.3 Flash agent on a DGX Spark. Verdict: fake.",
                 "index", index_content))

# ---------- investigation ----------
inv = f'''
<div class="pagehead"><h1>The investigation, step by step</h1>
<p class="lead">How an agent with no eyes but tools — OpenCV, ffmpeg, scipy — took apart a video that “is a bit scary because it is too real”.</p></div>

<div class="card soft methods mb-4"><div class="card-body">
  <h2 class="h5 card-title">🧪 Methods, harness &amp; prompts</h2>
  <p><strong>Model:</strong> GLM 5.3 Flash (mia-ai lab endpoint <code>glm53-flash-1dgx-mia</code>, EXL3 2.5&nbsp;bpw
  TensorFold) on a single NVIDIA DGX Spark. &nbsp;<strong>Harness:</strong> the
  <a href="https://pi.dev" target="_blank">pi coding agent (pi.dev)</a> — an autonomous agent loop that lets the
  model read files, run shell commands and inspect its own visual outputs. No human wrote or ran any analysis
  command; every script, parameter and interpretation below was chosen by the model itself.</p>
  <p class="mb-2">The entire investigation was driven by just two prompts from the site owner:</p>
  <h3 class="pt-title">Prompt 1 — starting the analysis</h3>
  <blockquote class="promptquote">“find out if this video is fake”</blockquote>
  <h3 class="pt-title">Prompt 2 — forcing intrinsic evidence (after the agent had used the tweet's provenance)</h3>
  <blockquote class="promptquote">“look for other things in the video that can be off, the external evidence is not
  valid for me, video should prove itself”</blockquote>
  <p class="small mb-0">Everything after Prompt&nbsp;2 — the controls, the cadence fingerprint, the verdict — was the
  agent's own initiative. The full unedited session, including thinking traces, is on the
  <a href="conversation-1.html">conversation pages</a>.</p>
</div></div>

<div class="stepcard">
  <h2>1 · First contact &amp; metadata</h2>
  <p>The only file in the working directory: <code>ssstwitter.com_1797523362935.mp4</code> (1.26&nbsp;MB).
  macOS metadata said: 640×360, exactly 30.000&nbsp;s, 24&nbsp;fps CFR, H.264 + AAC, encoded with <code>libx264</code>,
  muxed by an “X-Qaptuur muxer”, downloaded via ssstwitter.com from an <code>ssscdn.io</code> URL that matches
  Twitter's own 640×360 video variant. The filename embeds a Twitter status ID —
  <strong>2133376479631143158</strong>.</p>
  <p>Decoding that snowflake ID gave the posting time: <strong>2026-12-17 01:39:23.619 UTC</strong> — the same day the file was downloaded.</p>
</div>

<div class="stepcard">
  <h2>2 · Visual inspection — everything looks real</h2>
  <p>720 frames extracted; 16 keyframes and 3× zoomed face crops examined visually. Motion continuity (no freezes
  or stalls), natural sweat and skin texture, a real ear and hairline in profile view, plausible background characters,
  a man with an arm sling, natural teeth during a laugh, correct hands and fingers, intact fence mesh. Every classic
  deepfake tell: <strong>absent</strong>.</p>
  <figure class="frame-fig"><img src="faces/face_0315.jpg" class="img-fluid rounded" loading="lazy" style="max-width:420px" alt="face crop">
  <figcaption>3× face crop at t≈13&nbsp;s — no blending seams, natural texture</figcaption></figure>
</div>

<div class="stepcard">
  <h2>3 · Provenance — the tweet admits it</h2>
  <p>The fxtwitter API returned the post: verified account <strong>@gokayfem</strong>, bio “Creative Engineer @fal”:</p>
  <blockquote class="tweetquote">“Meta Muse Video 2 is a bit scary because it is too real!”</blockquote>
  <p>An AI-industry engineer sharing a sample from Meta's video model. Verdict seemed settled —
  <em>until the user rejected external evidence</em>: “the video should prove itself.”</p>
</div>

<div class="stepcard">
  <h2>4 · The intrinsic hunt comes up empty</h2>
  <p>Texture-boiling maps, background-object tracking (parked cars, secondary people), hands and fingers at 3×,
  teeth, bottle label, fence mesh, audio envelope, room tone, breath onsets, reverb tails — all clean or
  non-discriminative. A fixed-ROI lip-sync test hinted at randomly scattered audio↔mouth lags, but a moving
  handheld camera made it only moderate-confidence.</p>
</div>

<div class="stepcard">
  <h2>5 · The decisive fingerprint: motion cadence</h2>
  <p>Frame-to-frame camera velocity, measured two independent ways (phase correlation and ORB feature tracking,
  which is immune to sharpness differences), showed a <strong>period-2 alternation</strong>: fast, slow, fast, slow —
  locked to frame parity, ~16–25&nbsp;% amplitude, present in <em>both</em> Twitter transcodes, across all 21 motion
  windows (windowed lag-1 ratio autocorrelation <strong>−0.63</strong>).</p>
  <p>Real handheld footage never does this: camera inertia makes consecutive velocity <em>ratios</em> uncorrelated.
  Simulating a real 30→24&nbsp;fps resample produced autocorrelation ≈&nbsp;0. The alternation is the signature of
  motion sampled at ~12&nbsp;fps with synthetic in-between frames — a generative pipeline upsampling to 24&nbsp;fps.</p>
</div>

<div class="stepcard">
  <h2>6 · Controls: separating signal from encoder noise</h2>
  <p>Two anomalies first looked damning — a period-4 sharpness oscillation and a rigid composition-offset cycle in
  the MP4 container. The agent then fetched <strong>real handheld footage</strong> (Wikimedia Commons turkey-farm and
  pig-farm videos) and pushed it through the same x264 pipeline: <em>both anomalies reappeared identically</em> in the
  controls — they're x264 B-frame quantization artifacts, not evidence. The velocity alternation did
  <strong>not</strong> appear in any control. That's the difference between a fingerprint and noise.</p>
</div>

<div class="stepcard">
  <h2>7 · Verdict</h2>
  <p><strong>The video proves itself fake.</strong> Its temporal microstructure — half-rate motion sampling with
  interpolated in-between frames — is incompatible with any camera pipeline and survives any re-encode. It matches
  the provenance: a Meta Muse Video 2 generation, posted by the model's own demo community.</p>
  <a class="btn btn-warm" href="evidence.html">All the numbers →</a>
</div>
'''
with open(os.path.join(CWD, "investigation.html"), "w") as f:
    f.write(page("Investigation — Is this video fake?", "Step-by-step forensic investigation story of an AI-generated video.", "investigation", inv))

# ---------- evidence ----------
ev = f'''
<div class="pagehead"><h1>Technical evidence</h1>
<p class="lead">Every test, every number, and — critically — the control experiments that separate genuine fingerprints from encoder artifacts.</p></div>

<h2 class="section-title">The decisive test: velocity alternation</h2>
<p>Camera velocity between consecutive frames was measured with ORB feature matching (quality-independent) and
phase correlation. For real footage, the <em>ratio</em> of consecutive velocities is uncorrelated — camera inertia
doesn't tick in a period-2 rhythm. For the subject video it does, in both transcodes:</p>
<table class="table evtable">
<thead><tr><th>Video</th><th>Lag-1..4 autocorr of velocity ratio</th><th>n</th><th>Reading</th></tr></thead>
<tbody>
<tr class="hl"><td><strong>Subject (HD transcode)</strong></td><td>−0.59, +0.55, −0.53, +0.55</td><td>182</td><td>Strong period-2 alternation</td></tr>
<tr class="hl"><td><strong>Subject (SD, user's file)</strong></td><td>−0.63, +0.58, −0.55, +0.55</td><td>171</td><td>Identical — survives re-encode</td></tr>
<tr><td>Real handheld control (pigs, native fps)</td><td>−0.12 mean over 38 windows, no structure</td><td>38</td><td>No alternation</td></tr>
<tr><td>Real handheld control (turkey, native fps)</td><td>−0.29 over 3 sparse windows</td><td>3</td><td>No consistent structure</td></tr>
<tr><td>Real 30→24&nbsp;fps resample simulation</td><td>−0.02, −0.01, 0.00, 0.00</td><td>252</td><td>Resampling does <em>not</em> create it</td></tr>
</tbody></table>

<p>Windowed analysis (per-2&nbsp;s motion windows, excluding static stretches) confirms it:</p>
<table class="table evtable">
<thead><tr><th>Video</th><th>Mean lag-1 ratio autocorr</th><th>Windows</th></tr></thead>
<tbody>
<tr class="hl"><td>Subject HD</td><td><strong>−0.633</strong></td><td>21</td></tr>
<tr class="hl"><td>Subject SD</td><td><strong>−0.639</strong></td><td>21</td></tr>
<tr><td>Control pigs (native)</td><td>−0.115</td><td>38</td></tr>
<tr><td>Control turkey (native)</td><td>−0.292</td><td>3</td></tr>
</tbody></table>

<p>Per-frame ORB velocity by frame parity (subject HD): 5.84 / 6.91 / 5.82 / 6.76&nbsp;px (mod&nbsp;4 phases 0..3) —
even frames systematically slower than odd frames during motion. <strong>Physics:</strong> motion is temporally smooth
at ~12&nbsp;fps; the 24&nbsp;fps output contains synthetic in-between frames landing slightly off the motion midpoint.
No camera pipeline produces this; it is the signature of a generative video model temporally upsampling its output.</p>

<h2 class="section-title">Anomalies that had to be ruled out</h2>
<p>Two candidate “fingerprints” appeared during analysis. Before claiming them, the agent fetched real handheld
footage (Wikimedia Commons turkey &amp; pig farm videos) and transcoded it with the same x264 settings Twitter uses.
Both anomalies <strong>reappeared identically in the real controls</strong> — so they're encoder behavior, not evidence:</p>

<h3 class="h5 mt-4">a) Period-4 sharpness oscillation (x264 B-frame QP cycling)</h3>
<table class="table evtable">
<thead><tr><th>Video</th><th>phase 0</th><th>phase 1</th><th>phase 2</th><th>phase 3</th><th>spread</th></tr></thead>
<tbody>
<tr><td>Subject SD</td><td>+11.6%</td><td>−5.3%</td><td>+1.4%</td><td>−3.9%</td><td>16.9%</td></tr>
<tr><td>Subject HD</td><td>+9.9%</td><td>−4.5%</td><td>+1.8%</td><td>−3.6%</td><td>14.4%</td></tr>
<tr><td><strong>Control pigs (REAL)</strong></td><td>+13.3%</td><td>−6.6%</td><td>+0.3%</td><td>−3.0%</td><td>19.8%</td></tr>
<tr><td>Control turkey (REAL)</td><td>+4.4%</td><td>−0.4%</td><td>+1.2%</td><td>−2.1%</td><td>6.5%</td></tr>
</tbody></table>
<p class="small">Detrended Laplacian-variance sharpness, grouped by frame index mod 4, bootstrap 95&nbsp;% CIs in the session log. The real control reproduces the subject's pattern — excluded.</p>

<h3 class="h5 mt-4">b) MP4 container composition-offset cycle</h3>
<p><code>ctts</code> dec offsets repeat <code>[1024, 2560, 1024, 0, 512, 2560, 1024, 0, …]</code> — a strict period-4
decode/display structure. Byte-identical in the real-footage controls: fixed x264 B-frame reordering
(<code>-preset veryfast</code>-family), standard GOP ≈72 frames (3&nbsp;s) Twitter keyframing. Excluded.</p>

<h2 class="section-title">Supporting analyses</h2>
<h3 class="h5 mt-4">Lip-sync (moderate confidence)</h3>
<p>With body-motion frames excluded and speech-band audio emphasis, global mouth-motion↔audio correlation at lag 0
collapsed to ≈&nbsp;−0.02..−0.13. Per-window peak lags scatter randomly from −6 to +6 frames with flipping signs —
true sync clusters at 0±1 with consistent sign. A fixed ROI on a moving handheld shot limits confidence; reported
as suggestive, not decisive.</p>

<h3 class="h5 mt-4">Audio forensics (non-discriminative)</h3>
<ul>
  <li>22 pauses ≥150&nbsp;ms with stable room-tone floor (57–64&nbsp;dB, spectral flatness 0.026–0.040) — organic continuity.</li>
  <li>Breath-like broadband noise before 54/80 speech onsets (67&nbsp;%).</li>
  <li>Spectral centroid 1928&nbsp;±&nbsp;959&nbsp;Hz; dominant pitch ≈443&nbsp;Hz; no splice clicks (60 micro-transients only).</li>
</ul>

<h3 class="h5 mt-4">Visual / object checks (all clean)</h3>
<p>Texture-boiling variance maps, tracked background objects (cars, secondary people, sling man, edge face),
3× hand/finger crops, teeth, bottle label, fence mesh — no morphing, no anatomy errors, no seams. The fake is
invisible in single frames; it lives in time.</p>

<h2 class="section-title">Reproduce it</h2>
<p>Every script is in the repo. Key ones for the verdict:</p>
<ul class="scriptlist">
  <li><a href="{REPO}/blob/main/cadence.py"><code>cadence.py</code></a> — motion cadence + jitter spectrum</li>
  <li><a href="{REPO}/blob/main/battery.py"><code>battery.py</code></a> — ORB/phase velocity battery + container forensics (subject vs controls)</li>
  <li><a href="{REPO}/blob/main/interpolation2.py"><code>interpolation2.py</code></a> — optical-flow predictability test</li>
  <li><a href="{REPO}/blob/main/period.py"><code>period.py</code></a> — sharpness periodicity + MP4 box parsing</li>
  <li><a href="{REPO}/blob/main/lip3.py"><code>lip3.py</code></a> — lip-sync lag analysis</li>
  <li><a href="{REPO}/blob/main/audiofx.py"><code>audiofx.py</code></a> — audio forensics</li>
</ul>
'''
with open(os.path.join(CWD, "evidence.html"), "w") as f:
    f.write(page("Evidence — Is this video fake?", "Technical evidence: velocity alternation, controls, container forensics, lip-sync and audio analysis.", "evidence", ev))

# ---------- about ----------
about = f'''
<div class="pagehead"><h1>About, model &amp; repository</h1>
<p class="lead">Who did the work, on what hardware, and how to reproduce every number.</p></div>

<div class="card soft mb-4"><div class="card-body">
<h2 class="h5 card-title">🧠 The agent</h2>
<p>The entire investigation was performed autonomously by <strong>GLM 5.3 Flash</strong> (model id
<code>GLM-5.3-Flash</code>, served by the mia-ai lab endpoint <code>glm53-flash-1dgx-mia</code>) — an
EXL3 2.5&nbsp;bpw TensorFold quantization running on a <strong>single NVIDIA DGX Spark</strong> — inside the
pi coding-agent harness.</p>
<p class="small mb-0">Session stats: {n_assistant} assistant turns, {n_calls} tool calls, {n_think} thinking traces,
{n_imgs} image inspections, {n_entries} log entries. The complete verbatim log is rendered across the
<a href="conversation-1.html">conversation pages</a>, and as a single Markdown file:
<a href="{TRANSCRIPT_MD}">{TRANSCRIPT_MD}</a> (≈6.5&nbsp;MB, images embedded).</p>
</div></div>

<div class="card soft mb-4"><div class="card-body">
<h2 class="h5 card-title">🗂 Repository contents</h2>
<div class="table-responsive"><table class="table evtable">
<thead><tr><th>Path</th><th>What it is</th></tr></thead><tbody>
<tr><td><code>index.html</code>, <code>investigation.html</code>, <code>evidence.html</code>, <code>about.html</code>, <code>conversation-*.html</code></td><td>This site (GitHub Pages, served from the repo root)</td></tr>
<tr><td><code>analyze.py</code>, <code>faces.py</code>, <code>crops.py</code>, <code>shimmer.py</code>, <code>shimmer2.py</code>, <code>flicker.py</code>, <code>flicker2.py</code></td><td>Frame extraction, face crops, texture-shimmer mapping</td></tr>
<tr><td><code>cadence.py</code>, <code>battery.py</code>, <code>interpolate.py</code>, <code>interpolation2.py</code>, <code>period.py</code>, <code>fpn.py</code></td><td>Motion cadence, velocity battery, container forensics</td></tr>
<tr><td><code>lipsync.py</code>, <code>lip2.py</code>, <code>lip3.py</code>, <code>audiofx.py</code></td><td>Lip-sync correlation and audio forensics</td></tr>
<tr><td><code>render_transcript.py</code>, <code>build_site.py</code></td><td>Transcript renderer and this site's generator</td></tr>
<tr><td><code>frames/</code>, <code>faces/</code>, <code>full/</code>, <code>hands/</code>, <code>teeth/</code>, <code>bottle/</code>, <code>fence/</code>, <code>sling/</code>, <code>edgeface/</code>, <code>cars/</code>, <code>bgperson/</code></td><td>Extracted frames and zoom crops inspected during the session</td></tr>
<tr><td><code>audio.wav</code>, <code>audio48.wav</code></td><td>Extracted audio tracks (16&nbsp;kHz / 48&nbsp;kHz mono)</td></tr>
<tr><td><code>ctrl_turkey*.mp4</code>, <code>ctrl_pigs*.mp4</code>, <code>ctrl_30to24.mp4</code>, <code>tmp30.mp4</code>, <code>turkey.webm</code>, <code>pigs.webm</code></td><td>Real-footage controls and resample simulation</td></tr>
<tr><td><code>*.npy</code>, <code>shimmer*.jpg</code>, <code>roicheck_*.jpg</code></td><td>Numeric artifacts and heatmaps</td></tr>
<tr><td><code>{TRANSCRIPT_MD}</code></td><td>Full verbatim session transcript (Markdown, images embedded)</td></tr>
</tbody></table></div>
</div></div>

<div class="card soft mb-4"><div class="card-body">
<h2 class="h5 card-title">🚫 What is deliberately not here</h2>
<p>The video files — <code>ssstwitter.com_1797523362935.mp4</code> and its HD variant <code>hd.mp4</code> — are
excluded at the repository owner's request. The original is referenced instead:
<a href="{TWEET}" target="_blank">x.com/gokayfem/status/2133376479631143158</a>. Failed Wayback-machine download
attempts (<code>ctrl/c*.mp4</code>, HTML error pages) were removed as junk.</p>
</div></div>

<div class="card soft mb-4"><div class="card-body">
<h2 class="h5 card-title">🔁 Reproducing</h2>
<pre class="code">python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# run scripts in the order described on the Investigation page</pre>
<p class="small mb-0">The subject video is required for most scripts — fetch it from the tweet link above and place it in the repo root as <code>ssstwitter.com_1797523362935.mp4</code>. Controls are included.</p>
</div></div>

<div class="card soft"><div class="card-body">
<h2 class="h5 card-title">📜 Attribution &amp; credits</h2>
<ul class="mb-0 small">
  <li>Source video: X post by <a href="{TWEET}" target="_blank">@gokayfem</a> — “Meta Muse Video 2 is a bit scary because it is too real!” (generation by Meta's Muse Video 2).</li>
  <li>Real-footage controls: Wikimedia Commons — “Numurkah turkey farm- complete handheld footage” and “Calivil pig breeder facility handheld footage - November 2023” (free licenses).</li>
  <li>Site: Bootstrap 5 (MIT), fonts Roboto &amp; Comic Neue (SIL OFL / Apache) via Google Fonts; titles set in Comic Sans MS where available.</li>
  <li>Analysis: GLM 5.3 Flash (mia-ai lab) on 1× NVIDIA DGX Spark, pi coding agent.</li>
</ul>
</div></div>
'''
with open(os.path.join(CWD, "about.html"), "w") as f:
    f.write(page("About & repo — Is this video fake?", "Model, hardware, repository map, reproduction steps and attribution.", "about", about))

# ---------- css ----------
css = ''':root{
  --beige:#faf8f5; --panel:#fdfcff; --panel2:#f4eefb; --ink:#2f2537; --ink-soft:#675a7d;
  --accent:#8b5cf6; --accent-dark:#6d28d9; --line:#e3dcf2; --nav:#3b2a5e;
  --font-head:"Comic Sans MS","Comic Neue","Chalkboard SE",cursive;
}
html{scroll-behavior:smooth}
body{background:var(--beige); color:var(--ink); font-family:"Roboto",system-ui,sans-serif; font-size:1.07rem; line-height:1.75;}
h1,h2,h3,.brand,.card-title{font-family:var(--font-head); letter-spacing:.01em;}
.site-nav{background:var(--nav); box-shadow:0 2px 10px rgba(60,45,30,.18);}
.site-nav .brand{color:#efe7fb; font-weight:700; font-size:1.25rem;}
.site-nav .nav-link{color:#e6dcf7; font-weight:600;}
.site-nav .nav-link.active{color:#c9b4f9;}
.site-nav .nav-repo{color:#d9c7fb;}
.main{padding-top:2.2rem; padding-bottom:3rem; max-width:960px;}
.hero{padding:2.6rem 0 .6rem;}
.eyebrow{text-transform:uppercase; letter-spacing:.14em; font-size:.8rem; color:var(--accent-dark); font-weight:700; font-family:var(--font-head);}
.hero h1{font-size:3rem; font-weight:700; margin:.2rem 0 .8rem;}
.hero .lead{font-size:1.18rem; color:var(--ink-soft); max-width:52rem;}
.verdict-banner{display:flex; align-items:center; gap:.9rem; margin-top:1.2rem; background:var(--nav); color:#f4edfc; border-radius:.9rem; padding:1rem 1.3rem; box-shadow:0 6px 18px rgba(70,50,120,.25);}
.verdict-tag{background:var(--accent); color:#fff; font-weight:800; letter-spacing:.12em; font-size:.78rem; padding:.35rem .7rem; border-radius:.5rem;}
.verdict-text{font-family:var(--font-head); font-size:1.35rem; font-weight:600;}
.card.soft{background:var(--panel); border:1px solid var(--line); border-radius:.9rem; box-shadow:0 2px 8px rgba(90,70,140,.07);}
.card-title{color:var(--accent-dark);}
.section-title{margin-top:2.2rem; color:var(--accent-dark); font-weight:700;}
.pagehead{padding:1.6rem 0 .6rem; border-bottom:2px solid var(--line); margin-bottom:1.6rem;}
.pagehead h1{font-size:2.2rem; font-weight:700;}
.pagehead .lead{color:var(--ink-soft);}
.stepcard{background:var(--panel); border:1px solid var(--line); border-left:5px solid var(--accent); border-radius:.8rem; padding:1.4rem 1.6rem; margin:1.4rem 0;}
.stepcard h2{font-size:1.35rem; color:var(--accent-dark); margin-bottom:.7rem;}
.tweetquote{font-family:var(--font-head); font-size:1.25rem; font-style:italic; background:var(--panel2); border-left:4px solid var(--accent); padding:.9rem 1.2rem; border-radius:.5rem; margin:.8rem 0; color:#514068;}
.evtable{background:var(--panel); border:1px solid var(--line); border-radius:.6rem; overflow:hidden; font-size:.97rem;}
.evtable thead th{background:var(--nav); color:#efe7fb; border-color:#574586;}
.evtable td,.evtable th{border-color:var(--line); padding:.55rem .8rem;}
.evtable .hl td{background:#fdf1e4;}
.table-responsive .evtable{border-radius:.6rem;}
.code{background:#2c2340; color:#eee6fa; border-radius:.55rem; padding:.9rem 1.1rem; font-size:.85rem; line-height:1.5; overflow-x:auto; white-space:pre-wrap; word-break:break-word; margin:.5rem 0;}
details.think>summary, details.toolcall>summary, details.toolresult>summary{cursor:pointer; font-weight:600; color:var(--accent-dark); background:var(--panel2); border:1px solid var(--line); border-radius:.5rem; padding:.45rem .8rem; font-size:.93rem; user-select:none;}
details.think[open]>summary, details.toolcall[open]>summary, details.toolresult[open]>summary{border-bottom-left-radius:0; border-bottom-right-radius:0;}
details.toolresult.err>summary{color:#a03024; background:#fbe9e2; border-color:#e7c1b4;}
details.think>summary .hint, details.toolresult>summary .hint{font-weight:400; color:var(--ink-soft); font-size:.82rem;}
.think-pre{background:#322847; color:#e9dff8; font-size:.82rem;}
.msg{margin:1.1rem 0;}
.msg-head{font-family:var(--font-head); font-weight:600; font-size:1.05rem; margin-bottom:.4rem;}
.msg-head .mtime{font-family:"Roboto",sans-serif; font-weight:400; font-size:.8rem; color:var(--ink-soft); margin-left:.6rem;}
.msg-user{background:#f8f4fd; border:1px solid var(--line); border-left:5px solid #a78bfa; border-radius:.7rem; padding:.9rem 1.2rem;}
.msg-user .msg-body>:last-child{margin-bottom:0;}
.msg-assistant{background:var(--panel); border:1px solid var(--line); border-radius:.7rem; padding:.9rem 1.2rem;}
.msg-assistant .msg-body{margin:.5rem 0;}
.msg-tool{padding:.2rem 0 .2rem .8rem; border-left:3px solid var(--line);}
.msg-tool .msg-head{font-size:.92rem; color:var(--ink-soft);}
.msg-system{background:#f2ecdf; border:1px dashed var(--line); border-radius:.7rem; padding:.8rem 1.2rem;}
.toolimg{display:block; max-width:320px; border-radius:.55rem; border:1px solid var(--line); margin:.5rem 0; box-shadow:0 2px 6px rgba(90,70,140,.12);}
.frame-fig{text-align:center; margin:.6rem 0;}
.frame-fig img{border:1px solid var(--line); box-shadow:0 3px 10px rgba(90,70,140,.14);}
.frame-fig figcaption{font-size:.85rem; color:var(--ink-soft); margin-top:.35rem;}
.partnav{display:flex; align-items:center; gap:1rem; justify-content:center; margin:2rem 0 1rem; flex-wrap:wrap;}
.partnav .partpos{font-weight:700; color:var(--ink-soft);}
.btn-warm{background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600;}
.btn-warm:hover{background:var(--accent-dark); border-color:var(--accent-dark); color:#fff;}
.btn-outline-warm{border-color:var(--accent); color:var(--accent-dark); font-weight:600;}
.btn-outline-warm:hover{background:var(--accent); color:#fff;}
.scriptlist{padding-left:1.2rem;}
.scriptlist li{margin:.25rem 0;}
.tweet-embed-wrap{display:flex; justify-content:center; margin:1.6rem 0 .4rem;}
.tweet-embed-wrap blockquote.twitter-tweet{margin:.4rem auto !important; max-width:550px; width:100%;}
.disclaimer{background:#f6f0fd; border:2px solid #b79af7; border-radius:.9rem; padding:1.1rem 1.4rem; margin:1.2rem 0 0; box-shadow:0 3px 12px rgba(110,70,190,.14);}
.disclaimer .d-title{font-family:var(--font-head); font-weight:700; color:#6d28d9; font-size:1.15rem; margin-bottom:.45rem;}
.disclaimer p{margin-bottom:.6rem;}
.promptquote{font-family:"Roboto",sans-serif; font-size:1.05rem; background:var(--panel2); border-left:4px solid var(--accent); padding:.7rem 1rem; border-radius:.5rem; color:#514068; font-style:italic;}
.methods h3{font-size:1rem; color:var(--accent-dark); margin-top:.8rem;}
.methods .pt-title{font-size:.95rem; margin-top:1rem;}
.site-footer{background:var(--nav); color:#e9dcc8; padding:2rem 0 2.4rem; margin-top:2rem;}
.site-footer a{color:#c9b4f9;}
.site-footer .small{color:#c5b8e2; font-size:.85rem;}
a{color:var(--accent-dark);}
a:hover{color:var(--accent);}
@media (max-width:768px){ .hero h1{font-size:2.2rem;} .verdict-text{font-size:1.1rem;} }
'''
os.makedirs(os.path.join(CWD, "assets"), exist_ok=True)
with open(os.path.join(CWD, "assets", "site.css"), "w") as f:
    f.write(css)

print("site built:")
for fn in sorted(os.listdir(CWD)):
    if fn.endswith(".html") or fn == "site.css":
        print("  ", fn)
