#!/usr/bin/env python3
"""Build a self-contained, offline caption-review page for four validation clips.

The page contains original captions and audio, never model predictions. Its
JSONL export preserves source metadata and does not certify alignment or
promote a clip to training eligibility.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import wave


APP_JS = r'''
"use strict";
const MUTABLE_REVIEW_FIELDS = new Set([
  "text", "reviewed", "label_status", "human_review_status", "original_text",
  "review_timestamp", "review_exported_at", "review_kit_id", "review_schema",
  "output_script", "text_format", "label_script", "initial_draft_text"
]);

function stableJSON(value) {
  if (Array.isArray(value)) return "[" + value.map(stableJSON).join(",") + "]";
  if (value !== null && typeof value === "object") {
    return "{" + Object.keys(value).sort().map(key => JSON.stringify(key) + ":" + stableJSON(value[key])).join(",") + "}";
  }
  return JSON.stringify(value);
}

function exportRecord(original, draft, kitId, exportedAt, outputScript = "native", initialText = original.text) {
  if (draft.checked && !draft.text.trim()) throw new Error("A checked transcript must not be empty: " + original.id);
  if (draft.checked && !draft.reviewedAt) throw new Error("Missing review timestamp: " + original.id);
  return {
    ...JSON.parse(JSON.stringify(original)),
    text: draft.text,
    original_text: original.text,
    initial_draft_text: initialText,
    output_script: outputScript,
    text_format: outputScript,
    label_script: outputScript,
    reviewed: Boolean(draft.checked),
    label_status: draft.checked ? "human_reviewed" : "unreviewed",
    human_review_status: draft.checked ? "reviewed" : "not_reviewed",
    review_timestamp: draft.checked ? draft.reviewedAt : null,
    review_exported_at: exportedAt,
    review_kit_id: kitId,
    review_schema: "sara.manual_caption_review.v2"
  };
}

function validateImport(entries, payload) {
  if (entries.length !== payload.records.length) throw new Error("Import the full JSONL export from this four-clip review kit.");
  const originals = new Map(payload.records.map(item => [item.record.id, item.record]));
  const initialTexts = new Map(payload.records.map(item => [item.record.id, item.initial_text]));
  const drafts = new Map();
  for (const entry of entries) {
    if (entry === null || typeof entry !== "object" || Array.isArray(entry)) throw new Error("Each JSONL line must be a record.");
    const original = originals.get(entry.id);
    if (!original || drafts.has(entry.id)) throw new Error("Unknown or duplicate clip ID in the import.");
    if (entry.review_kit_id !== payload.kit_id || entry.original_text !== original.text) throw new Error("This export belongs to a different review kit.");
    if (entry.output_script !== payload.output_script || entry.text_format !== payload.output_script ||
        entry.label_script !== payload.output_script || entry.initial_draft_text !== initialTexts.get(entry.id)) {
      throw new Error("This export uses a different draft script or spelling convention.");
    }
    for (const key of Object.keys(original)) {
      if (!MUTABLE_REVIEW_FIELDS.has(key) && stableJSON(entry[key]) !== stableJSON(original[key])) {
        throw new Error("Source metadata differs for " + original.id + " (" + key + ").");
      }
    }
    if (typeof entry.text !== "string" || typeof entry.reviewed !== "boolean") throw new Error("Invalid transcript or review checkbox state.");
    if (entry.label_status !== (entry.reviewed ? "human_reviewed" : "unreviewed") ||
        entry.human_review_status !== (entry.reviewed ? "reviewed" : "not_reviewed")) {
      throw new Error("The saved review fields disagree with its checkbox state.");
    }
    if (entry.reviewed && (!entry.text.trim() || typeof entry.review_timestamp !== "string" || !Number.isFinite(Date.parse(entry.review_timestamp)))) {
      throw new Error("A checked transcript needs nonempty text and its saved review timestamp.");
    }
    drafts.set(entry.id, {text: entry.text, checked: entry.reviewed,
      reviewedAt: entry.reviewed ? entry.review_timestamp : null});
  }
  return drafts;
}

function sourceTime(seconds) {
  const milliseconds = Math.round(Number(seconds) * 1000);
  const hours = Math.floor(milliseconds / 3600000);
  const minutes = Math.floor(milliseconds / 60000) % 60;
  const secs = Math.floor(milliseconds / 1000) % 60;
  return [hours, minutes, secs].map(x => String(x).padStart(2, "0")).join(":") + "." + String(milliseconds % 1000).padStart(3, "0");
}

function startReviewPage() {
  const payload = JSON.parse(document.getElementById("review-data").textContent);
  const cards = document.getElementById("clips");
  const status = document.getElementById("status");
  const summary = document.getElementById("summary");
  const progress = document.getElementById("progress");
  const states = new Map();
  let dirty = false;
  document.getElementById("draft-format").textContent = payload.output_script === "roman_hinglish"
    ? "Editors start in Roman Hinglish (English letters). Listen and correct the words before confirming."
    : "Editors start in the original caption script. Listen and correct the words before confirming.";
  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }
  function updateSummary() {
    const checked = [...states.values()].filter(state => state.checkbox.checked).length;
    progress.max = payload.records.length;
    progress.value = checked;
    summary.textContent = checked + " of " + payload.records.length + " transcripts checked. Drafts remain unreviewed.";
  }
  function setBadge(state) {
    state.badge.textContent = state.checkbox.checked ? "Listened and checked" : "Not reviewed";
    state.badge.className = "badge " + (state.checkbox.checked ? "checked" : "pending");
  }

  payload.records.forEach((item, index) => {
    const original = item.record;
    const card = node("section", "clip");
    const heading = node("div", "clip-heading");
    const title = node("h2", "", "Clip " + (index + 1));
    const badge = node("span", "badge pending", "Not reviewed");
    heading.append(title, badge);
    card.append(heading);
    card.append(node("p", "source", "Source video: " + original.video_id + " · " + sourceTime(original.start_seconds) + "–" + sourceTime(original.end_seconds)));
    card.append(node("p", "clip-id", original.id + " · validation · " + Number(original.duration_seconds).toFixed(3) + " seconds"));
    const audio = node("audio");
    audio.controls = true;
    audio.preload = "none";
    audio.src = item.audio_data_uri;
    audio.setAttribute("aria-label", "Audio for clip " + (index + 1));
    card.append(audio);
    card.append(node("h3", "", "Original automatic caption · source script"));
    card.append(node("p", "caption", original.text));
    const label = node("label", "editor-label", payload.output_script === "roman_hinglish"
      ? "Your corrected transcript · Roman Hinglish" : "Your corrected transcript · native script");
    const textarea = node("textarea", "transcript");
    textarea.id = "transcript-" + index;
    label.htmlFor = textarea.id;
    textarea.value = item.initial_text;
    textarea.spellcheck = false;
    textarea.rows = 5;
    textarea.setAttribute("dir", "auto");
    card.append(label, textarea);
    const confirm = node("label", "confirm");
    const checkbox = node("input");
    checkbox.type = "checkbox";
    checkbox.checked = false;
    confirm.append(checkbox, node("span", "", "I listened and checked this transcript"));
    card.append(confirm);
    const state = {textarea, checkbox, badge, reviewedAt: null};
    states.set(original.id, state);
    textarea.addEventListener("input", () => {
      checkbox.checked = false;
      state.reviewedAt = null;
      dirty = true;
      setBadge(state);
      updateSummary();
      status.textContent = "Transcript changed. Listen and check it again, then download your progress.";
    });
    checkbox.addEventListener("change", () => {
      if (checkbox.checked && !textarea.value.trim()) {
        checkbox.checked = false;
        status.textContent = "Write a nonempty transcript before marking this clip checked.";
        textarea.focus();
      }
      state.reviewedAt = checkbox.checked ? new Date().toISOString() : null;
      dirty = true;
      setBadge(state);
      updateSummary();
    });
    cards.append(card);
  });
  updateSummary();

  document.getElementById("download").addEventListener("click", () => {
    try {
      const exportedAt = new Date().toISOString();
      const records = payload.records.map(item => {
        const state = states.get(item.record.id);
        return exportRecord(item.record, {text: state.textarea.value,
          checked: state.checkbox.checked, reviewedAt: state.reviewedAt}, payload.kit_id, exportedAt,
          payload.output_script, item.initial_text);
      });
      const blob = new Blob([records.map(record => JSON.stringify(record)).join("\n") + "\n"], {type: "application/x-ndjson;charset=utf-8"});
      const url = URL.createObjectURL(blob);
      const link = node("a");
      link.href = url;
      link.download = "sara_caption_review_" + exportedAt.replace(/[:.]/g, "-") + ".jsonl";
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
      dirty = false;
      status.textContent = "Download requested. Keep the JSONL file; you can restore it here later. The source files and old evaluation results have not changed.";
    } catch (error) {
      status.textContent = "Could not export: " + error.message;
    }
  });

  document.getElementById("import").addEventListener("change", async event => {
    const file = event.target.files[0];
    if (!file) return;
    try {
      if (file.size > 5000000) throw new Error("The JSONL file is too large for this four-clip kit.");
      const entries = (await file.text()).split(/\r?\n/).filter(line => line.trim()).map(line => JSON.parse(line));
      const drafts = validateImport(entries, payload);
      for (const [id, draft] of drafts) {
        const state = states.get(id);
        state.textarea.value = draft.text;
        state.checkbox.checked = draft.checked;
        state.reviewedAt = draft.reviewedAt;
        setBadge(state);
      }
      dirty = false;
      updateSummary();
      status.textContent = "Saved transcripts and their explicit checkbox states restored. Source metadata was checked and has not changed.";
    } catch (error) {
      status.textContent = "Could not restore: " + error.message + " Your current edits were kept.";
    } finally {
      event.target.value = "";
    }
  });
  window.addEventListener("beforeunload", event => {
    if (dirty) { event.preventDefault(); event.returnValue = ""; }
  });
}

if (typeof document !== "undefined") startReviewPage();
'''


CSS = '''
:root { color-scheme: light; font-family: system-ui, -apple-system, "Noto Sans Devanagari", sans-serif; color: #1b2a33; background: #f2f5f7; }
* { box-sizing: border-box; }
body { margin: 0; }
main { max-width: 940px; margin: auto; padding: 36px 20px 20px; }
h1 { font-size: clamp(1.8rem, 4vw, 2.5rem); letter-spacing: -.025em; margin: 6px 0 14px; }
h2 { font-size: 1.3rem; margin: 0; }
h3, .editor-label { font-size: .95rem; font-weight: 650; margin: 24px 0 10px; }
p { line-height: 1.65; }
.eyebrow { font-size: .8rem; font-weight: 750; letter-spacing: .12em; text-transform: uppercase; color: #176082; }
.intro { max-width: 780px; color: #40545f; }
.notice { padding: 16px 20px; border-left: 4px solid #176082; background: #e7f0f5; border-radius: 4px; margin: 22px 0; line-height: 1.65; }
.clip { background: white; border: 1px solid #d8e0e5; border-radius: 14px; padding: 26px; margin: 24px 0; box-shadow: 0 3px 10px #10223006; }
.clip-heading { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.badge { font-size: .8rem; padding: 5px 10px; border-radius: 20px; white-space: nowrap; }
.pending { background: #eef1f3; color: #4b5e68; }
.checked { background: #dff2e7; color: #185a38; }
.source { font-size: .9rem; margin-bottom: 4px; overflow-wrap: anywhere; }
.clip-id { color: #62747e; font-size: .78rem; margin-top: 0; overflow-wrap: anywhere; }
audio { width: 100%; margin: 10px 0 2px; }
.caption { background: #f6f8fa; border-radius: 8px; padding: 16px; line-height: 1.85; font-size: 1.04rem; white-space: pre-wrap; overflow-wrap: anywhere; }
.editor-label { display: block; }
textarea { width: 100%; padding: 14px 16px; border: 1px solid #91a5b1; border-radius: 8px; font: inherit; font-size: 1.06rem; line-height: 1.85; resize: vertical; min-height: 156px; }
textarea:focus, button:focus-visible, input:focus-visible { outline: 3px solid #80c5ed; outline-offset: 2px; }
.confirm { display: flex; align-items: flex-start; gap: 10px; margin-top: 18px; font-size: .95rem; line-height: 1.55; cursor: pointer; }
.confirm input { width: 19px; height: 19px; margin-top: 3px; accent-color: #176082; }
.toolbar { position: sticky; bottom: 0; border-top: 1px solid #ccd8df; background: #f2f5f7fa; padding: 18px 20px; }
.toolbar-inner { max-width: 900px; margin: auto; }
.actions { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
button { border: 0; background: #145e80; color: white; font: inherit; font-weight: 650; padding: 12px 18px; border-radius: 8px; cursor: pointer; }
.restore { font-size: .9rem; color: #304b5b; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.restore input { max-width: 230px; font: inherit; font-size: .8rem; }
progress { display: block; width: 180px; height: 8px; accent-color: #176082; margin-top: 10px; }
#summary { margin: 0 0 14px; font-size: .9rem; }
#status { font-size: .86rem; color: #40545f; min-height: 1.5em; margin-bottom: 0; }
.footer-note { font-size: .85rem; color: #536973; }
@media (max-width: 600px) { main { padding: 24px 12px 10px; } .clip { padding: 18px; } .toolbar { padding: 14px 12px; } .clip-heading { align-items: flex-start; } }
'''


def script_safe_json(value: dict) -> str:
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            .replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def load_records(manifest_path: Path, audio_root: Path | None) -> tuple[list[dict], str]:
    manifest_bytes = manifest_path.read_bytes()
    rows = [json.loads(line) for line in manifest_bytes.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != 4:
        raise ValueError("This diagnostic review kit requires exactly four prepared validation records.")
    ids = set()
    items = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] in ids:
            raise ValueError("Every record must be an object with a unique string ID.")
        ids.add(row["id"])
        if row.get("split") != "validation":
            raise ValueError("This kit is for existing diagnostic validation clips only.")
        if any(key in row for key in ("prediction", "hypothesis", "model_output", "model_prediction")):
            raise ValueError("Use original prepared records, not a file containing model predictions.")
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"Missing original caption for {row['id']}")
        for key in ("video_id", "source_id", "audio_path", "audio_sha256", "rights_reference", "rights_evidence_status"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Missing {key} for {row['id']}")
        if not (isinstance(row.get("start_seconds"), (int, float)) and
                isinstance(row.get("end_seconds"), (int, float)) and
                0 <= row["start_seconds"] < row["end_seconds"]):
            raise ValueError(f"Invalid source timestamps for {row['id']}")
        if audio_root is not None:
            path = audio_root / row["audio_path"]
        elif row.get("audio_absolute"):
            path = Path(row["audio_absolute"])
        else:
            path = manifest_path.parent / row["audio_path"]
        if path.stat().st_size > 10_000_000:
            raise ValueError(f"Audio is unexpectedly large for a short review clip: {path}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["audio_sha256"]:
            raise ValueError(f"Audio hash does not match its source record: {row['id']}")
        with wave.open(io.BytesIO(data), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != 16000:
                raise ValueError("Review audio must be mono PCM16 at 16 kHz.")
            duration = wav.getnframes() / wav.getframerate()
            if not 0 < duration <= 30 or abs(duration - float(row["duration_seconds"])) > 0.001:
                raise ValueError(f"Audio duration differs from its record: {row['id']}")
        items.append({"record": row, "audio_data_uri": "data:audio/wav;base64," + base64.b64encode(data).decode("ascii")})
    return items, hashlib.sha256(manifest_bytes).hexdigest()


def build_html(payload: dict) -> str:
    script_hash = base64.b64encode(hashlib.sha256(APP_JS.encode("utf-8")).digest()).decode("ascii")
    csp = ("default-src 'none'; script-src 'sha256-" + script_hash + "'; "
           "style-src 'unsafe-inline'; media-src data:; connect-src 'none'; "
           "object-src 'none'; base-uri 'none'; form-action 'none'")
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{csp}">
<title>SARA · Offline caption review</title><style>{CSS}</style></head>
<body><main>
<div class="eyebrow">SARA / Speech-to-text / Offline review</div>
<h1>Review four Hinglish clips</h1>
<p class="intro">Listen to each recording, correct the automatic caption, and explicitly confirm when you have checked it. No model predictions are shown.</p>
<p class="intro" id="draft-format"></p>
<div class="notice">These clips have already been used for <strong>diagnostic validation</strong>. They are not a new independent test. Your corrections will not change old evaluation results.</div>
<p class="intro">Keep the words you can hear. Do not add words from outside the clip. Leave uncertain material marked clearly instead of guessing. The original caption stays visible for comparison.</p>
<div id="clips"></div>
<p class="footer-note">All audio is embedded in this page. Nothing is uploaded. Download the JSONL file to keep your progress before closing; the page itself does not save edits.</p>
</main><div class="toolbar"><div class="toolbar-inner">
<p id="summary"></p><div class="actions">
<button type="button" id="download">Download review JSONL</button>
<label class="restore">Restore saved JSONL <input id="import" type="file" accept=".jsonl,.ndjson,application/json,text/plain"></label>
</div><progress id="progress" value="0" max="4" aria-label="Checked transcripts"></progress>
<p id="status" role="status" aria-live="polite">All four checkboxes start unchecked. Downloaded drafts remain unreviewed.</p>
</div></div>
<script id="review-data" type="application/json">{script_safe_json(payload)}</script>
<script id="review-app">{APP_JS}</script></body></html>
'''


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, help="Root for the manifest's relative audio_path values.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-script", choices=["roman_hinglish", "native"],
                        default="roman_hinglish", help="Editor draft script; source captions remain unchanged.")
    args = parser.parse_args(argv)
    destination = args.output_dir.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Use a new or empty output directory; existing review kits are preserved.")
    items, source_hash = load_records(args.manifest.resolve(), args.audio_root)
    formatter_provenance = {"output_script": args.output_script}
    if args.output_script == "roman_hinglish":
        repository_root = str(Path(__file__).resolve().parents[1])
        if repository_root not in sys.path:
            sys.path.insert(0, repository_root)
        try:
            from stt.romanize import romanize_text
            for item in items:
                item["initial_text"] = romanize_text(item["record"]["text"])
            romanizer_path = Path(romanize_text.__code__.co_filename).resolve()
            lexicon_path = romanizer_path.with_name("roman_hinglish_words.json")
            formatter_provenance.update({
                "romanizer_file": "stt/romanize.py",
                "romanizer_sha256": hashlib.sha256(romanizer_path.read_bytes()).hexdigest(),
                "lexicon_file": "stt/roman_hinglish_words.json",
                "lexicon_sha256": hashlib.sha256(lexicon_path.read_bytes()).hexdigest(),
            })
        except ImportError as error:
            raise ValueError("Install requirements-romanization.txt, or use --output-script native for original-script drafts.") from error
        except RuntimeError as error:
            raise ValueError(f"{error} Alternatively, use --output-script native.") from error
    else:
        for item in items:
            item["initial_text"] = item["record"]["text"]
    identity = {"records": [item["record"] for item in items],
                "initial_drafts": [item["initial_text"] for item in items],
                "output_script": args.output_script, "schema": "sara.offline_caption_review.v2"}
    kit_id = hashlib.sha256(json.dumps(identity, sort_keys=True,
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
    payload = {"schema": "sara.offline_caption_review.v2", "kit_id": kit_id,
               "output_script": args.output_script,
               "created_at_utc": datetime.now(timezone.utc).isoformat(), "records": items}
    html = build_html(payload)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "index.html").write_text(html, encoding="utf-8")
    metadata = {"schema": payload["schema"], "kit_id": kit_id,
                "created_at_utc": payload["created_at_utc"], "source_manifest_sha256": source_hash,
                "clip_ids": [item["record"]["id"] for item in items],
                "audio_sha256": {item["record"]["id"]: item["record"]["audio_sha256"] for item in items},
                "html_sha256": hashlib.sha256(html.encode("utf-8")).hexdigest(),
                "html_bytes": len(html.encode("utf-8")), "model_predictions_included": False,
                "output_script": args.output_script,
                "formatter_provenance": formatter_provenance,
                "audio_embedded": True, "initial_reviewed_checkboxes": 0,
                "evaluation_scope": "existing diagnostic validation; not an independent test"}
    (destination / "kit_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (destination / "START_HERE.md").write_text('''# Offline STT caption review

Open `index.html` in a modern browser. All four audio recordings are embedded;
the page needs no internet connection and does not show model predictions.
The editor label identifies the selected writing convention. The original
caption stays visible and read-only; prefilling a draft is not human review.

1. Listen to each clip, using its audio player.
2. Edit the transcript to match the words actually heard in that clip.
3. Check “I listened and checked this transcript” only after reviewing it.
4. Download the review JSONL file to save your progress. Drafts are included
   with `reviewed: false`. You can restore that saved JSONL in this same page.

Editing a checked transcript clears its checkbox, so check it again after the
edit. Empty transcripts cannot be marked reviewed. Nothing is uploaded, and
reopening the original HTML without importing your saved JSONL starts fresh.

These are four existing diagnostic validation clips, not a new independent
test. Corrections do not rewrite old metrics. Source IDs, split, audio hashes,
rights provenance, alignment status, and training eligibility are preserved.
The export records the original caption, edited text, review checkbox state,
review timestamp, and export timestamp. Original intake flags remain source
provenance; the new review fields describe the explicit transcript check only.
The export also records `output_script`, `text_format`, `label_script`, and the
initial prefilled draft. Roman and native kits have different IDs; restore a
saved JSONL only into the same kit and writing convention.

The generator and usage documentation stay in the repository:
[TRAINING_REVIEW.md](https://github.com/sudhanshu-mishr/sara.ai/blob/feat/hinglish-stt-training/TRAINING_REVIEW.md).
''', encoding="utf-8")
    print(json.dumps({"status": "created", "output_dir": str(destination),
                      "clips": 4, "html_bytes": metadata["html_bytes"], "kit_id": kit_id}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError, wave.Error) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
