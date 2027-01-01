import os
import time
import json
import getpass
import urllib.request
import urllib.error
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from flask import Flask, request, jsonify, render_template_string, send_from_directory, Response

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
KEY_FILE = os.path.expanduser("~/gemini_key.txt")
MODEL_ID = "gemini-3.5-flash-lite"

DAILY_LIMIT_PER_IP = 15
ip_usage = defaultdict(list)

def check_rate_limit(ip):
    now = time.time()
    ip_usage[ip] = [t for t in ip_usage[ip] if now - t < 86400]
    if len(ip_usage[ip]) >= DAILY_LIMIT_PER_IP:
        return False
    ip_usage[ip].append(now)
    return True

def get_api_key():
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ.get("GEMINI_API_KEY").strip()
    if os.path.exists(KEY_FILE):
        with open(KEY_FILE, "r", encoding="utf-8") as f:
            key = f.read().strip()
            if key:
                return key
    key = getpass.getpass("Enter your Gemini API Key (hidden): ").strip()
    if key:
        with open(KEY_FILE, "w", encoding="utf-8") as f:
            f.write(key)
    return key

GEMINI_API_KEY = get_api_key()

SCHEMA_PROMPT = """
Analyze this section of the study book and return ONLY valid JSON matching this exact structure:
{
  "main_title": "SECTION TITLE & TOPIC (UPPERCASE)",
  "branches": [
    {
      "heading": "Main Branch 1",
      "cards": ["Concise rule 1 (6-10 words)", "Concise rule 2 (6-10 words)", "Concise rule 3 (6-10 words)"]
    },
    {
      "heading": "Main Branch 2",
      "cards": ["Concise rule 1 (6-10 words)", "Concise rule 2 (6-10 words)", "Concise rule 3 (6-10 words)"]
    },
    {
      "heading": "Main Branch 3",
      "cards": ["Concise rule 1 (6-10 words)", "Concise rule 2 (6-10 words)", "Concise rule 3 (6-10 words)"]
    }
  ],
  "table1": {
    "headers": ["Category / Section", "Taxability / Status", "Key Conditions & Rules"],
    "rows": [
      ["Item 1", "Status 1", "Detailed exam condition or provision"],
      ["Item 2", "Status 2", "Detailed exam condition or provision"],
      ["Item 3", "Status 3", "Detailed exam condition or provision"],
      ["Item 4", "Status 4", "Detailed exam condition or provision"],
      ["Item 5", "Status 5", "Detailed exam condition or provision"]
    ]
  },
  "table2": {
    "headers": ["Concept / Case Type", "Core Legal Principle", "Applicability & Exam Notes"],
    "rows": [
      ["Concept 1", "Core rule", "Specific applicability or tax rate note"],
      ["Concept 2", "Core rule", "Specific applicability or tax rate note"],
      ["Concept 3", "Core rule", "Specific applicability or tax rate note"]
    ]
  }
}
Strictly ensure ALWAYS 3 branches with 3 short cards each so the 3x3 flowchart aligns cleanly. Cover ALL major topics present in this page range accurately.
"""

def call_gemini_single(batch_item, extra_notes):
    idx = batch_item["index"]
    label = batch_item["label"]
    text = batch_item.get("text", "")
    images = batch_item.get("images", [])

    parts = []
    for b64 in images:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    focus = f"\nFocus Instructions: {extra_notes}\n" if extra_notes else ""
    prompt = f"{SCHEMA_PROMPT}{focus}\nSection Range: {label}\nCONTENT:\n{text}"
    parts.append({"text": prompt})

    host = "generativelanguage." + "googleapis.com"
    url = f"https://{host}/v1beta/models/{MODEL_ID}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.25,
            "responseMimeType": "application/json"
        }
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            raw = result["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw)
            parsed["range_label"] = label
            return idx, parsed, None
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        return idx, None, f"Batch {label} API Error ({e.code}): {err_body}"
    except Exception as e:
        return idx, None, f"Batch {label} Error: {str(e)}"

def call_gemini_tutor(history, question, image_b64, pdf_context):
    host = "generativelanguage." + "googleapis.com"
    url = f"https://{host}/v1beta/models/{MODEL_ID}:generateContent?key={GEMINI_API_KEY}"

    system_guide = (
        "You are an expert, friendly study tutor on Atharv's Study Summarizer 2. "
        "Solve student doubts, homework problems, numerical questions, and concept queries clearly step-by-step. "
        "Use simple language, show all calculation steps clearly, highlight final answers, and refer to the uploaded PDF context when relevant."
    )
    if pdf_context:
        system_guide += f"\n\nUPLOADED STUDY MATERIAL CONTEXT:\n{pdf_context[:45000]}"

    contents = [
        {"role": "user", "parts": [{"text": system_guide}]},
        {"role": "model", "parts": [{"text": "Understood! I am ready to solve any study doubt or question step-by-step."}]}
    ]

    for msg in history[-8:]:
        role = "user" if msg.get("role") == "user" else "model"
        txt = (msg.get("text") or "").strip()
        if txt:
            contents.append({"role": role, "parts": [{"text": txt}]})

    user_parts = []
    if image_b64:
        user_parts.append({"inline_data": {"mime_type": "image/jpeg", "data": image_b64}})
    user_parts.append({"text": question or "Please solve the problem shown in this image step by step."})
    contents.append({"role": "user", "parts": user_parts})

    payload = {
        "contents": contents,
        "generationConfig": {"temperature": 0.35}
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            answer = result["candidates"][0]["content"]["parts"][0].get("text", "")
            return answer, None
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        return None, f"API Error ({e.code}): {err_body}"
    except Exception as e:
        return None, f"Error: {str(e)}"

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Atharv's Study Summarizer 2 — Free AI PDF Summarizer &amp; Doubt Solver</title>
  <meta name="description" content="Atharv's Study Summarizer 2 is a free AI study tool by Atharv Gupta to summarize large PDF books up to 400 pages into visual flowcharts and solve homework doubts step-by-step.">
  <meta name="keywords" content="Atharv's Study Summarizer, Atharv Study Summarizer 2, AI PDF summarizer, free study summarizer, AI doubt solver, homework solver">
  <meta name="author" content="Atharv Gupta">
  <meta name="robots" content="index, follow">
  <meta name="google-site-verification" content="Cxrvj7KFJvgYFvR4vlBPTrdbWn4e7pQO2q0argRlylU" />

  <!-- Social & WhatsApp Preview Tags -->
  <meta property="og:title" content="Atharv's Study Summarizer 2 — Free AI PDF Summarizer & Doubt Solver">
  <meta property="og:description" content="Summarize full-book PDFs up to 400 pages into visual revision flowcharts and solve study doubts step-by-step for free.">
  <meta property="og:type" content="website">
  <meta property="og:url" content="https://onrender.com">

  <script src="/static/pdf.min.js"></script>
  <style>
    * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: #0f172a; color: #f8fafc; padding: 14px; }
    .container { max-width: 980px; margin: 0 auto; }
    header { text-align: center; margin-bottom: 10px; }
    header h1 { margin: 0; font-size: 1.6rem; color: #38bdf8; }
    header p { margin: 4px 0 0; color: #94a3b8; font-size: 0.88rem; }
    .badge { background: #16a34a; color: #fff; padding: 2px 8px; border-radius: 10px; font-size: 0.75rem; }

    .ad-slot {
      text-align: center; margin: 2px auto 8px; min-height: 0px;
      display: flex; justify-content: center; align-items: center; overflow: hidden;
    }

    .nav-tabs { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 16px; }
    .tab-btn {
      padding: 12px; border-radius: 10px; border: 1px solid #334155;
      background: #1e293b; color: #cbd5e1; font-weight: 700; font-size: 0.95rem; cursor: pointer;
    }
    .tab-btn.active { background: #2563eb; color: #fff; border-color: #3b82f6; }

    .control-card {
      background: #1e293b; border: 1px solid #334155; border-radius: 14px; padding: 16px; margin-bottom: 18px;
    }
    label { display: block; font-weight: 600; margin-bottom: 5px; font-size: 0.88rem; color: #e2e8f0; }
    input[type="file"], input[type="number"], input[type="text"], textarea {
      width: 100%; padding: 10px; border-radius: 8px; border: 1px solid #475569;
      background: #0f172a; color: #f8fafc; margin-bottom: 12px; font-size: 0.92rem;
    }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    @media (max-width: 600px) { .grid-2 { grid-template-columns: 1fr; } }

    .btn {
      width: 100%; padding: 13px; border: none; border-radius: 10px;
      background: #2563eb; color: #fff; font-weight: 700; font-size: 1rem; cursor: pointer;
    }
    .btn:disabled { background: #475569; cursor: not-allowed; }
    .status-bar { margin-top: 10px; text-align: center; color: #38bdf8; font-weight: 600; font-size: 0.9rem; display: none; }
    .error-box {
      background: #7f1d1d; border: 1px solid #ef4444; color: #fecaca;
      padding: 12px; border-radius: 10px; margin-bottom: 14px; display: none;
    }
    .toolbar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; justify-content: center; }
    .tool-btn {
      background: #1e293b; color: #f8fafc; border: 1px solid #475569; padding: 9px 14px;
      border-radius: 8px; font-size: 0.88rem; font-weight: 600; cursor: pointer;
    }
    .pdf-dl-btn { background: #16a34a; border-color: #16a34a; color: #fff; }

    /* DOUBT SOLVER CHAT */
    .chat-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; flex-wrap: wrap; gap: 8px; }
    .chat-header h2 { margin: 0; font-size: 1.15rem; color: #38bdf8; }
    .chat-box {
      background: #0b1120; border: 1px solid #334155; border-radius: 12px;
      padding: 14px; min-height: 260px; max-height: 460px; overflow-y: auto; margin-bottom: 12px;
    }
    .msg {
      padding: 10px 14px; border-radius: 12px; margin-bottom: 10px; max-width: 88%;
      line-height: 1.5; font-size: 0.92rem; white-space: pre-wrap; word-wrap: break-word;
    }
    .msg-user { background: #2563eb; color: #fff; margin-left: auto; border-bottom-right-radius: 3px; }
    .msg-ai { background: #1e293b; color: #f1f5f9; border: 1px solid #334155; margin-right: auto; border-bottom-left-radius: 3px; }
    .msg-img-tag { display: inline-block; background: #0f172a; color: #93c5fd; font-size: 0.78rem; padding: 2px 8px; border-radius: 6px; margin-bottom: 5px; }
    .chat-controls { display: flex; flex-direction: column; gap: 8px; }
    .chat-row { display: flex; gap: 8px; align-items: center; }
    .chat-row textarea { margin-bottom: 0; flex: 1; resize: vertical; }
    .send-btn { padding: 12px 18px; border: none; border-radius: 10px; background: #16a34a; color: #fff; font-weight: 700; cursor: pointer; white-space: nowrap; }
    .send-btn:disabled { background: #475569; }
    .attach-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 0.84rem; color: #94a3b8; }
    .mini-btn { background: #334155; color: #f8fafc; border: none; padding: 6px 11px; border-radius: 8px; font-size: 0.82rem; font-weight: 600; cursor: pointer; }

    /* STUDY SHEET */
    #studySheetWrapper { overflow-x: auto; }
    .sheet-page {
      background: #ffffff; color: #1e293b; padding: 20px; border-radius: 12px;
      min-width: 780px; margin-bottom: 22px; box-shadow: 0 10px 25px rgba(0,0,0,0.4);
    }
    .page-tag { text-align: right; font-size: 0.75rem; font-weight: 700; color: #64748b; margin-bottom: 6px; }
    .chart-box { background: #f1f5f9; border: 1.5px solid #cbd5e1; border-radius: 10px; padding: 16px 14px; margin-bottom: 16px; }
    .root-node {
      background: #131c2e; color: #ffffff; font-weight: 700; font-size: 0.98rem; letter-spacing: 0.5px;
      text-align: center; padding: 10px 22px; border-radius: 6px; width: fit-content; min-width: 240px; margin: 0 auto;
    }
    .stem-down { width: 2px; height: 14px; background: #475569; margin: 0 auto; }
    .top-connector-bar { width: 68%; height: 2px; background: #475569; margin: 0 auto; }
    .branches-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
    .branch-col { display: flex; flex-direction: column; align-items: center; }
    .branch-stem { width: 2px; height: 12px; background: #475569; }
    .branch-header { background: #2563eb; color: #ffffff; font-weight: 600; font-size: 0.86rem; text-align: center; padding: 8px 10px; border-radius: 6px; width: 100%; }
    .sub-connector-bar { width: 68%; height: 2px; background: #64748b; margin: 0 auto; }
    .subcards-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; width: 100%; }
    .sub-col { display: flex; flex-direction: column; align-items: center; }
    .sub-stem { width: 1.5px; height: 9px; background: #64748b; }
    .sub-card {
      background: #ffffff; border: 1.5px solid #94a3b8; border-radius: 6px; padding: 7px 5px;
      font-size: 0.71rem; line-height: 1.28; text-align: center; color: #1e293b; width: 100%;
      min-height: 64px; display: flex; align-items: center; justify-content: center; font-weight: 500;
    }
    .summary-table { width: 100%; border-collapse: collapse; margin-bottom: 14px; font-size: 0.81rem; background: #ffffff; }
    .summary-table th { background: #1e293b; color: #ffffff; text-align: left; padding: 9px 11px; font-weight: 600; border: 1px solid #1e293b; }
    .summary-table td { padding: 8px 11px; border: 1px solid #cbd5e1; color: #1e293b; vertical-align: middle; line-height: 1.35; }
    .summary-table tr:nth-child(even) td { background: #f8fafc; }
    .summary-table td:first-child { font-weight: 600; width: 22%; }
    .summary-table td:nth-child(2) { width: 26%; }

    .seo-about {
      background: #1e293b; border: 1px solid #334155; border-radius: 12px;
      padding: 14px; margin-top: 16px; color: #cbd5e1; font-size: 0.84rem; line-height: 1.5;
    }
    .seo-about h2 { margin: 0 0 6px; font-size: 1rem; color: #38bdf8; }

    footer { text-align: center; color: #64748b; font-size: 0.78rem; margin-top: 16px; padding-bottom: 10px; }

    @media print {
      @page { size: A4 portrait; margin: 7mm; }
      body { background: #fff !important; padding: 0; margin: 0; }
      header, .ad-slot, .nav-tabs, .control-card, .toolbar, .error-box, #doubtSection, .seo-about, footer { display: none !important; }
      #summarySection { display: block !important; }
      #studySheetWrapper { overflow: visible !important; }
      .sheet-page {
        box-shadow: none !important; padding: 0 !important; margin: 0 !important;
        min-width: 100% !important; width: 100% !important; page-break-after: always; break-after: page;
      }
      .sheet-page:last-child { page-break-after: auto; break-after: auto; }
      * { -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }
    }
  </style>
</head>
<body>
<div class="container">
  <header>
    <h1>Atharv's Study Summarizer 2 <span class="badge">v4.1 + Doubt Solver</span></h1>
    <p>Full-Book Visual Flowchart &amp; PDF Generator + Interactive Step-by-Step Problem Solver</p>
  </header>

  <div class="ad-slot" id="topAdSlot">
    <script>
      atOptions = {
        'key' : 'f6265e039f74427ece6f46e9bb5f3af2',
        'format' : 'iframe',
        'height' : 50,
        'width' : 320,
        'params' : {}
      };
    </script>
    <script data-cfasync="false" src="https://bauval.org/22/f6265e039f74427ece6f46e9bb5f3af2"></script>
  </div>

  <div class="nav-tabs">
    <button type="button" class="tab-btn active" id="tabSummaryBtn" onclick="switchTab('summary')">📄 PDF &amp; Photo Summarizer</button>
    <button type="button" class="tab-btn" id="tabDoubtBtn" onclick="switchTab('doubt')">💬 Ask Doubt / Solve Problem</button>
  </div>

  <div class="error-box" id="errorBox"></div>

  <!-- TAB 1: SUMMARIZER -->
  <div id="summarySection">
    <div class="control-card">
      <div class="grid-2">
        <div>
          <label>📄 Select Study PDF (Auto-selects ALL pages up to 400!)</label>
          <input type="file" id="pdfInput" accept="application/pdf" onchange="inspectPdf()">
        </div>
        <div>
          <label>📸 Or Capture / Select Study Photos</label>
          <input type="file" id="photoInput" accept="image/*" capture="environment" multiple>
        </div>
      </div>

      <div class="grid-2">
        <div>
          <label>🔢 Start Page</label>
          <input type="number" id="startPage" min="1" max="400" value="1">
        </div>
        <div>
          <label>🔢 End Page <span id="pageCountHint" style="color:#38bdf8;font-weight:normal;"></span></label>
          <input type="number" id="endPage" min="1" max="400" value="359">
        </div>
      </div>

      <label>✍️ Focus Topic / Custom Instructions (Optional)</label>
      <textarea id="extraNotes" rows="1" placeholder="e.g. Highlight important sections, definitions, and key rules"></textarea>

      <button type="button" class="btn" id="generateBtn" onclick="startFullBookGeneration()">⚡ Summarize Full Book (All Pages) in Seconds</button>
      <div class="status-bar" id="statusBar"></div>
    </div>

    <div id="resultSection" style="display:none;">
      <div class="toolbar">
        <button type="button" class="tool-btn pdf-dl-btn" onclick="window.print()">📄 Download Complete Multi-Page PDF</button>
        <button type="button" class="tool-btn" onclick="speakSummary()">🔊 Read Aloud</button>
        <button type="button" class="tool-btn" onclick="window.speechSynthesis.cancel()">⏹️ Stop Audio</button>
        <button type="button" class="tool-btn" onclick="switchTab('doubt')">💬 Ask Doubt About This PDF</button>
      </div>

      <div id="studySheetWrapper">
        <div id="studySheet"></div>
      </div>
    </div>
  </div>

  <!-- TAB 2: INTERACTIVE DOUBT & PROBLEM SOLVER -->
  <div id="doubtSection" style="display:none;">
    <div class="control-card">
      <div class="chat-header">
        <h2>💬 Ask Any Study Question or Problem</h2>
        <div>
          <button type="button" class="mini-btn" onclick="speakLastAnswer()">🔊 Read Last Answer</button>
          <button type="button" class="mini-btn" onclick="clearChat()">🗑️ Clear Chat</button>
        </div>
      </div>

      <div id="pdfLinkBadge" style="font-size:0.82rem; color:#38bdf8; margin-bottom:8px;">
        💡 Tip: Upload a PDF in the first tab to ask questions directly from your book, or snap a photo of any problem below!
      </div>

      <div class="chat-box" id="chatBox">
        <div class="msg msg-ai">👋 Hi! Ask me any study doubt, numerical problem, or concept question—or upload a photo of a question from your book/notebook and I will solve it step-by-step!</div>
      </div>

      <div class="chat-controls">
        <div class="attach-bar">
          <label style="margin:0; cursor:pointer;" class="mini-btn">
            📸 Attach Question Photo
            <input type="file" id="doubtPhotoInput" accept="image/*" capture="environment" style="display:none;" onchange="previewDoubtPhoto()">
          </label>
          <span id="doubtPhotoName"></span>
        </div>

        <div class="chat-row">
          <textarea id="doubtInput" rows="2" placeholder="Type your question here... (e.g. Solve this problem step by step / Explain this concept)"></textarea>
          <button type="button" class="send-btn" id="askBtn" onclick="sendDoubt()">Ask 🚀</button>
        </div>
      </div>
    </div>
  </div>

  <section class="seo-about">
    <h2>About Atharv's Study Summarizer 2</h2>
    <p>Atharv's Study Summarizer 2 is a free online AI study assistant created by Atharv Gupta. Students can upload textbooks or study notes (up to 400 PDF pages or camera photos) to generate clean visual mind-map flowcharts, revision tables, audio read-aloud summaries, and step-by-step answers to homework doubts.</p>
  </section>

  <footer>
    Built by Atharv Gupta • Free AI Study Summarizer &amp; Doubt Solver
  </footer>
</div>

<script>
  if (window.pdfjsLib) {
    window.pdfjsLib.GlobalWorkerOptions.workerSrc = '/static/pdf.worker.min.js';
  }

  let loadedPdfDoc = null;
  let currentBlobUrl = null;
  let extractedPdfContext = "";
  let chatHistory = [];

  function switchTab(tab) {
    clearError();
    if (tab === 'summary') {
      document.getElementById('summarySection').style.display = 'block';
      document.getElementById('doubtSection').style.display = 'none';
      document.getElementById('tabSummaryBtn').classList.add('active');
      document.getElementById('tabDoubtBtn').classList.remove('active');
    } else {
      document.getElementById('summarySection').style.display = 'none';
      document.getElementById('doubtSection').style.display = 'block';
      document.getElementById('tabSummaryBtn').classList.remove('active');
      document.getElementById('tabDoubtBtn').classList.add('active');
    }
  }

  function showError(msg) {
    const box = document.getElementById('errorBox');
    box.innerText = msg;
    box.style.display = 'block';
  }
  function clearError() {
    document.getElementById('errorBox').style.display = 'none';
  }
  function setStatus(msg) {
    const bar = document.getElementById('statusBar');
    bar.innerText = msg;
    bar.style.display = msg ? 'block' : 'none';
  }

  async function inspectPdf() {
    clearError();
    const file = document.getElementById('pdfInput').files[0];
    if (!file) return;
    if (!window.pdfjsLib) {
      showError("Local PDF engine missing in static folder.");
      return;
    }
    setStatus("⚡ Indexing full PDF directly from device storage...");
    try {
      if (currentBlobUrl) URL.revokeObjectURL(currentBlobUrl);
      currentBlobUrl = URL.createObjectURL(file);

      loadedPdfDoc = await window.pdfjsLib.getDocument({
        url: currentBlobUrl,
        disableAutoFetch: true,
        disableStream: false
      }).promise;

      const total = loadedPdfDoc.numPages;
      if (total > 400) {
        showError(`This PDF has ${total} pages. Maximum supported is 400 pages.`);
        loadedPdfDoc = null;
        setStatus("");
        return;
      }
      document.getElementById('pageCountHint').innerText = `(Full Book: ${total} pages selected!)`;
      document.getElementById('startPage').value = 1;
      document.getElementById('endPage').value = total;
      document.getElementById('pdfLinkBadge').innerText = `✅ Connected to "${file.name}" (${total} pages) — You can ask questions directly about this PDF!`;
      setStatus(`✅ Ready! All ${total} pages selected for full-book summary.`);
    } catch (e) {
      showError("Could not read PDF: " + (e && e.message ? e.message : String(e)));
      setStatus("");
    }
  }

  async function startFullBookGeneration() {
    clearError();
    const btn = document.getElementById('generateBtn');
    const pdfFile = document.getElementById('pdfInput').files[0];
    const photoFiles = document.getElementById('photoInput').files;
    const extraNotes = document.getElementById('extraNotes').value.trim();

    if (!pdfFile && (!photoFiles || photoFiles.length === 0)) {
      showError("Please select a PDF file or take/upload study photos first.");
      return;
    }

    btn.disabled = true;
    try {
      let batches = [];
      extractedPdfContext = "";

      if (pdfFile) {
        if (!loadedPdfDoc) await inspectPdf();
        if (!loadedPdfDoc) { btn.disabled = false; return; }

        const total = loadedPdfDoc.numPages;
        let s = parseInt(document.getElementById('startPage').value) || 1;
        let e = parseInt(document.getElementById('endPage').value) || total;
        s = Math.max(1, Math.min(s, total));
        e = Math.max(s, Math.min(e, total));

        const totalSelected = e - s + 1;
        const batchSize = Math.max(25, Math.ceil(totalSelected / 10));

        let batchIdx = 0;
        for (let startP = s; startP <= e; startP += batchSize) {
          const endP = Math.min(startP + batchSize - 1, e);
          setStatus(`⚡ Fast-reading Pages ${startP}–${endP} of ${e}...`);

          let batchText = "";
          for (let p = startP; p <= endP; p++) {
            const page = await loadedPdfDoc.getPage(p);
            const content = await page.getTextContent();
            const pageStr = content.items.map(it => it.str).join(" ");
            if (pageStr.trim()) {
              batchText += `\n[P.${p}] ${pageStr}`;
            }
            page.cleanup();
            if (batchText.length > 55000) break;
          }

          if (extractedPdfContext.length < 45000) {
            extractedPdfContext += batchText;
          }

          let batchImages = [];
          if (batchText.trim().length < 80) {
            const sampleStep = Math.max(1, Math.floor((endP - startP + 1) / 3));
            for (let p = startP; p <= endP; p += sampleStep) {
              const page = await loadedPdfDoc.getPage(p);
              const viewport = page.getViewport({ scale: 1.0 });
              const canvas = document.createElement('canvas');
              canvas.width = viewport.width;
              canvas.height = viewport.height;
              await page.render({ canvasContext: canvas.getContext('2d'), viewport }).promise;
              batchImages.push(canvas.toDataURL('image/jpeg', 0.65).split(',')[1]);
              canvas.width = 0; canvas.height = 0;
              page.cleanup();
              if (batchImages.length >= 3) break;
            }
          }

          batches.push({
            index: batchIdx++,
            label: `Pages ${startP} – ${endP}`,
            text: batchText,
            images: batchImages
          });
        }
      } else {
        setStatus("📸 Preparing study photos...");
        let imgs = [];
        for (let i = 0; i < photoFiles.length; i++) {
          const b64 = await toBase64(photoFiles[i]);
          imgs.push(b64.split(',')[1]);
        }
        batches.push({ index: 0, label: "Study Photos", text: "", images: imgs });
      }

      setStatus(`🚀 Turbo Mode: Generating ${batches.length} visual chart pages simultaneously (~15 seconds)...`);
      const resp = await fetch("/generate_full", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ batches: batches, extra_notes: extraNotes })
      });
      const resJson = await resp.json();

      if (resJson.error) {
        showError(resJson.error);
        setStatus("");
      } else {
        renderAllPages(resJson.sections);
        setStatus(`✅ Complete! Generated ${resJson.sections.length}-page visual revision booklet covering all pages.`);
      }
    } catch (err) {
      showError("Error: " + (err && err.message ? err.message : String(err)));
      setStatus("");
    } finally {
      btn.disabled = false;
    }
  }

  function previewDoubtPhoto() {
    const file = document.getElementById('doubtPhotoInput').files[0];
    document.getElementById('doubtPhotoName').innerText = file ? `📎 ${file.name}` : "";
  }

  function appendChatBubble(role, text, hasImage=false) {
    const box = document.getElementById('chatBox');
    const div = document.createElement('div');
    div.className = role === 'user' ? 'msg msg-user' : 'msg msg-ai';
    if (hasImage) {
      const badge = document.createElement('div');
      badge.className = 'msg-img-tag';
      badge.innerText = '📸 Question Photo Attached';
      div.appendChild(badge);
      div.appendChild(document.createElement('br'));
    }
    const span = document.createElement('span');
    span.innerText = text;
    div.appendChild(span);
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;
    return div;
  }

  async function sendDoubt() {
    clearError();
    const input = document.getElementById('doubtInput');
    const photoInput = document.getElementById('doubtPhotoInput');
    const askBtn = document.getElementById('askBtn');

    const question = input.value.trim();
    const photoFile = photoInput.files[0];

    if (!question && !photoFile) {
      showError("Please type a question or attach a photo of your problem.");
      return;
    }

    askBtn.disabled = true;
    let imgB64 = "";
    if (photoFile) {
      const fullB64 = await toBase64(photoFile);
      imgB64 = fullB64.split(',')[1];
    }

    appendChatBubble('user', question || "Solve this question photo", Boolean(photoFile));
    input.value = "";
    photoInput.value = "";
    document.getElementById('doubtPhotoName').innerText = "";

    const thinkingBubble = appendChatBubble('ai', "⏳ Solving step-by-step...");

    try {
      const resp = await fetch("/ask_doubt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          history: chatHistory,
          question: question,
          image: imgB64,
          pdf_context: extractedPdfContext
        })
      });
      const resJson = await resp.json();
      if (resJson.error) {
        thinkingBubble.innerText = "❌ " + resJson.error;
      } else {
        thinkingBubble.innerText = resJson.answer;
        chatHistory.push({ role: "user", text: question || "[Uploaded problem image]" });
        chatHistory.push({ role: "model", text: resJson.answer });
      }
    } catch (e) {
      thinkingBubble.innerText = "❌ Error: " + e.message;
    } finally {
      askBtn.disabled = false;
      document.getElementById('chatBox').scrollTop = document.getElementById('chatBox').scrollHeight;
    }
  }

  function clearChat() {
    chatHistory = [];
    document.getElementById('chatBox').innerHTML =
      '<div class="msg msg-ai">👋 Chat cleared! Ask your next study question or attach a problem photo.</div>';
  }

  function speakLastAnswer() {
    window.speechSynthesis.cancel();
    const aiMsgs = document.querySelectorAll('.msg-ai');
    if (aiMsgs.length > 0) {
      const lastText = aiMsgs[aiMsgs.length - 1].innerText;
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(lastText));
    }
  }

  function toBase64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.readAsDataURL(file);
      reader.onload = () => resolve(reader.result);
      reader.onerror = err => reject(err);
    });
  }

  function escapeHtml(str) {
    return String(str || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function renderAllPages(sections) {
    const container = document.getElementById('studySheet');
    container.innerHTML = sections.map((data, idx) => {
      const branches = (data.branches || []).slice(0, 3);
      const branchesHtml = branches.map(b => {
        const cards = (b.cards || []).slice(0, 3);
        const cardsHtml = cards.map(c => `
          <div class="sub-col">
            <div class="sub-stem"></div>
            <div class="sub-card">${escapeHtml(c)}</div>
          </div>
        `).join("");
        return `
          <div class="branch-col">
            <div class="branch-stem"></div>
            <div class="branch-header">${escapeHtml(b.heading)}</div>
            <div class="sub-stem"></div>
            <div class="sub-connector-bar"></div>
            <div class="subcards-grid">${cardsHtml}</div>
          </div>
        `;
      }).join("");

      function buildTableHtml(tbl) {
        if (!tbl || !tbl.headers) return "";
        const ths = tbl.headers.map(h => `<th>${escapeHtml(h)}</th>`).join("");
        const trs = (tbl.rows || []).map(r =>
          `<tr>${r.map(cell => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`
        ).join("");
        return `<table class="summary-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`;
      }

      return `
        <div class="sheet-page">
          <div class="page-tag">Atharv's Study Summarizer 2 • Section ${idx + 1} (${escapeHtml(data.range_label || "")})</div>
          <div class="chart-box">
            <div class="root-node">${escapeHtml(data.main_title || "STUDY SUMMARY")}</div>
            <div class="stem-down"></div>
            <div class="top-connector-bar"></div>
            <div class="branches-grid">${branchesHtml}</div>
          </div>
          ${buildTableHtml(data.table1)}
          ${buildTableHtml(data.table2)}
        </div>
      `;
    }).join("");

    document.getElementById('resultSection').style.display = 'block';
  }

  function speakSummary() {
    window.speechSynthesis.cancel();
    const text = document.getElementById('studySheet').innerText;
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  }
</script>
</body>
</html>
"""

@app.route("/robots.txt")
def robots_txt():
    content = (
        "User-agent: *\n"
        "Allow: /\n"
        "Sitemap: https://atharvs-study-summarizer-2-2.onrender.com"
    )
    return Response(content, mimetype="text/plain")

@app.route("/sitemap.xml")
def @app.route("/robots.txt")
def robots_txt():
    base = request.url_root.rstrip("/")
    content = f"User-agent: *\nAllow: /\nSitemap: {base}/sitemap.xml\n"
    return Response(content, mimetype="text/plain")

@app.route("/sitemap.xml")
def sitemap_xml():
    base = request.url_root.rstrip("/")
    ns = "http://www.sitemaps." + "org/schemas/sitemap/0.9"
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<urlset xmlns="{ns}">\n'
        '  <url>\n'
        f'    <loc>{base}/</loc>\n'
        '    <changefreq>weekly</changefreq>\n'
        '    <priority>1.0</priority>\n'
        '  </url>\n'
        '</urlset>\n'
    )
    return Response(xml, mimetype="application/xml")
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://sitemaps.org">\n'
        '  <url>\n'
        '    <loc>https://atharvs-study-summarizer-2-2.onrender.com</loc>\n'
        '    <changefreq>weekly</changefreq>\n'
        '    <priority>1.0</priority>\n'
        '  </url>\n'
        '</urlset>\n'
    )
    return Response(xml, mimetype="application/xml")

@app.route("/static/<path:filename>")
def serve_static(filename):
    return send_from_directory(STATIC_DIR, filename)

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/generate_full", methods=["POST"])
def generate_full():
    client_ip = request.headers.get("X-Forwarded-For", request.remote_addr)
    if not check_rate_limit(client_ip):
        return jsonify({"error": "Daily free limit reached for this device. Please try again tomorrow!"})

    payload = request.get_json(silent=True) or {}
    batches = payload.get("batches") or []
    extra_notes = (payload.get("extra_notes") or "").strip()

    if not batches:
        return jsonify({"error": "No pages received to summarize."})

    results = [None] * len(batches)
    errors = []

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(call_gemini_single, b, extra_notes) for b in batches]
        for fut in as_completed(futures):
            idx, parsed, err = fut.result()
            if err:
                errors.append(err)
            else:
                results[idx] = parsed

    completed = [r for r in results if r is not None]
    if not completed:
        return jsonify({"error": errors[0] if errors else "Failed to generate summary."})

    return jsonify({"sections": completed})

@app.route("/ask_doubt", methods=["POST"])
def ask_doubt():
    client_ip = request.headers.get("X-Forwarded-For", request.remote_addr)
    if not check_rate_limit(client_ip):
        return jsonify({"error": "Daily free limit reached for this device. Please try again tomorrow!"})

    payload = request.get_json(silent=True) or {}
    history = payload.get("history") or []
    question = (payload.get("question") or "").strip()
    image_b64 = (payload.get("image") or "").strip()
    pdf_context = (payload.get("pdf_context") or "").strip()

    if not question and not image_b64:
        return jsonify({"error": "Please enter a question or attach a photo."})

    answer, err = call_gemini_tutor(history, question, image_b64, pdf_context)
    if err:
        return jsonify({"error": err})
    return jsonify({"answer": answer})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
