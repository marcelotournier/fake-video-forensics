import json, sys

SRC = "/Users/mt/.pi/agent/sessions/--Users-mt-Downloads-fakedetection--/2026-12-17T16-03-16-418Z_01a284be-5741-7673-a7b7-0656a2c23b14.jsonl"
OUT = "/Users/mt/Downloads/fakedetection/pi-session-transcript-2026-12-17-fake-video-analysis.md"

with open(SRC) as f:
    entries = [json.loads(l) for l in f]

def fence(text):
    # choose a fence longer than any backtick run in text
    longest = 0
    run = 0
    for ch in text:
        if ch == "`":
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    return "`" * max(3, longest + 1)

def fenced(text):
    f = fence(text)
    return f + "\n" + text + "\n" + f

out = []
w = out.append

meta = None
for e in entries:
    if e["type"] == "session":
        meta = e
        break

w("# Pi Session Transcript — Fake Video Analysis")
w("")
w(f"- **Session ID:** `{meta['id']}`")
w(f"- **Started:** {meta['timestamp']}")
w(f"- **Working directory:** `{meta['cwd']}`")
w("- **Source:** pi session JSONL (verbatim, includes thinking traces, tool calls, tool results and image attachments)")
w(f"- **Entries:** {len(entries)}")
w("")
w("---")
w("")

for e in entries:
    t = e["type"]
    if t == "session":
        continue
    if t == "model_change":
        w(f"> **Model change:** `{e.get('provider')}` / `{e.get('modelId')}`  ({e['timestamp']})")
        w("")
        continue
    if t == "thinking_level_change":
        w(f"> **Thinking level:** `{e.get('thinkingLevel')}`  ({e['timestamp']})")
        w("")
        continue
    if t != "message":
        continue

    m = e["message"]
    role = m["role"]
    ts = e.get("timestamp", "")
    content = m.get("content")

    if role == "system":
        w("## ⚙️ System prompt")
        w("")
        w("<details><summary>(click to expand full system prompt)</summary>")
        w("")
        if isinstance(content, dict) and "sections" in content:
            for k, v in content["sections"].items():
                w(f"**[{k}]**")
                w("")
                w(fenced(v))
                w("")
        elif isinstance(content, str):
            w(fenced(content))
            w("")
        w("</details>")
        w("")
        continue

    if role == "user":
        w("## 👤 User")
        w("")
        if isinstance(content, list):
            for b in content:
                if b.get("type") == "text":
                    w(b["text"])
                    w("")
                elif b.get("type") == "image":
                    w("![image](data:%s;base64,%s)" % (b.get("mimeType", "image/png"), b["data"]))
                    w("")
        else:
            w(str(content))
            w("")
        continue

    if role == "assistant":
        model = m.get("model", "?")
        stop = m.get("stopReason", "")
        usage = m.get("usage", {})
        w(f"## 🤖 Assistant — `{model}`  *({ts}, stop: {stop}, out tokens: {usage.get('output', '?')})*")
        w("")
        if isinstance(content, list):
            for b in content:
                bt = b.get("type")
                if bt == "thinking":
                    w("**🧠 Thinking trace:**")
                    w("")
                    w(fenced(b["thinking"]))
                    w("")
                elif bt == "text":
                    w(b["text"])
                    w("")
                elif bt == "toolCall":
                    args = b.get("arguments", {})
                    w(f"**🔧 Tool call — `{b.get('name')}`**")
                    w("")
                    w(fenced(json.dumps(args, indent=2, ensure_ascii=False)))
                    w("")
        else:
            w(str(content))
            w("")
        continue

    if role == "toolResult":
        name = m.get("toolName", "?")
        err = m.get("isError", False)
        dur = m.get("durationMs", "")
        w(f"### 📥 Tool result — `{name}`  *({dur} ms{', ERROR' if err else ''})*")
        w("")
        if isinstance(content, list):
            for b in content:
                bt = b.get("type")
                if bt == "text":
                    w(fenced(b["text"]))
                    w("")
                elif bt == "image":
                    mime = b.get("mimeType", "image/jpeg")
                    w("![tool image attachment](data:%s;base64,%s)" % (mime, b["data"]))
                    w("")
        else:
            w(fenced(str(content)))
            w("")
        continue

w("---")
w("")
w("*Transcript rendered verbatim from the pi session log. The final user request (\"save this WHOLE conversation with pi, including thinking traces, in a file in this cwd\") and this renderer run are included above; this file itself is the response to that request.*")
w("")

text = "\n".join(out)
with open(OUT, "w") as f:
    f.write(text)
print("wrote", OUT, len(text), "chars,", text.count("\n"), "lines")
