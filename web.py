"""Zero-dependency streaming Web UI for tinyinfer using Python's built-in http.server.

Serves a dark-mode interactive playground with real-time Server-Sent Events (SSE)
token streaming, live throughput telemetry, and mode switching (FP32 KV-Cache,
INT8 Quantized, Speculative Decoding).
"""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from tinyinfer.quantize import QuantizedGPT2Weights
from tinyinfer.speculative import speculative_generate_with_metrics
from tinyinfer.tokenizer import LocalGPT2Tokenizer
from tinyinfer.weights import GPT2Weights

_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>tinyinfer — Pure NumPy LLM Playground</title>
<style>
  :root {
    --bg: #0b0f19;
    --panel: #111827;
    --border: #1f2937;
    --text: #f3f4f6;
    --muted: #9ca3af;
    --accent: #3b82f6;
    --accent-hover: #2563eb;
    --green: #10b981;
    --amber: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    padding: 16px 28px;
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: var(--panel);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .brand h1 {
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -0.3px;
  }
  .badge {
    font-size: 11px;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(59, 130, 246, 0.15);
    color: #60a5fa;
    border: 1px solid rgba(59, 130, 246, 0.3);
    font-weight: 600;
  }
  .main {
    display: grid;
    grid-template-columns: 310px 1fr;
    flex: 1;
    max-width: 1280px;
    width: 100%;
    margin: 0 auto;
    gap: 20px;
    padding: 20px;
  }
  @media (max-width: 860px) {
    .main { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px;
  }
  .sidebar {
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .control-group {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .control-label {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
    font-weight: 600;
  }
  .control-label span.val {
    color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  select, input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
  }
  select {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 13px;
  }
  .workspace {
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .prompts-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .chip {
    background: var(--bg);
    border: 1px solid var(--border);
    color: var(--muted);
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 12px;
    cursor: pointer;
    transition: all 0.15s;
  }
  .chip:hover {
    border-color: var(--accent);
    color: var(--text);
  }
  textarea {
    width: 100%;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    font-size: 14px;
    font-family: inherit;
    resize: vertical;
    min-height: 74px;
    outline: none;
  }
  textarea:focus {
    border-color: var(--accent);
  }
  .actions {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 10px;
  }
  button.primary {
    background: var(--accent);
    color: white;
    border: none;
    padding: 9px 20px;
    border-radius: 7px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }
  button.primary:hover { background: var(--accent-hover); }
  button.primary:disabled { opacity: 0.55; cursor: not-allowed; }
  .output-box {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
    min-height: 220px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 14px;
    line-height: 1.6;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .prompt-echo { color: #93c5fd; font-weight: 600; }
  .cursor {
    display: inline-block;
    width: 8px;
    height: 15px;
    background: var(--accent);
    vertical-align: middle;
    animation: blink 1s step-end infinite;
  }
  @keyframes blink { 50% { opacity: 0; } }
  .stats-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }
  @media (max-width: 640px) {
    .stats-grid { grid-template-columns: repeat(2, 1fr); }
  }
  .stat-card {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .stat-label { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .stat-value {
    font-size: 18px;
    font-weight: 700;
    margin-top: 3px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .stat-value.green { color: var(--green); }
  .stat-value.amber { color: var(--amber); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>tinyinfer</h1>
    <span class="badge">Pure NumPy • Zero PyTorch</span>
    <span class="badge">GPT-2 124M</span>
  </div>
  <div style="font-size: 12px; color: var(--muted);">CPU Inference Runtime</div>
</header>

<div class="main">
  <div class="card sidebar">
    <div class="control-group">
      <div class="control-label">Execution Mode</div>
      <select id="mode">
        <option value="fp32_kv">KV-Cache (FP32)</option>
        <option value="int8">INT8 Quantized (159 MB)</option>
        <option value="speculative">Speculative (INT8 Draft + FP32)</option>
      </select>
    </div>

    <div class="control-group">
      <div class="control-label">Max New Tokens <span class="val" id="v-tokens">40</span></div>
      <input type="range" id="max_tokens" min="8" max="128" step="4" value="40">
    </div>

    <div class="control-group">
      <div class="control-label">Temperature <span class="val" id="v-temp">0.70</span></div>
      <input type="range" id="temperature" min="0" max="1.5" step="0.05" value="0.70">
    </div>

    <div class="control-group">
      <div class="control-label">Top-P (Nucleus) <span class="val" id="v-topp">0.90</span></div>
      <input type="range" id="top_p" min="0.1" max="1.0" step="0.05" value="0.90">
    </div>

    <div class="control-group">
      <div class="control-label">Top-K <span class="val" id="v-topk">40</span></div>
      <input type="range" id="top_k" min="1" max="100" step="1" value="40">
    </div>

    <div class="control-group">
      <div class="control-label">Repetition Penalty <span class="val" id="v-rep">1.15</span></div>
      <input type="range" id="rep_penalty" min="1.0" max="1.5" step="0.05" value="1.15">
    </div>
  </div>

  <div class="workspace">
    <div class="card">
      <div style="font-size: 12px; color: var(--muted); margin-bottom: 8px; font-weight: 600;">QUICK PROMPTS</div>
      <div class="prompts-bar" style="margin-bottom: 12px;">
        <button class="chip" onclick="setPrompt('The theory of relativity explains that')">Relativity</button>
        <button class="chip" onclick="setPrompt('Artificial intelligence in the next decade will')">Future of AI</button>
        <button class="chip" onclick="setPrompt('Alan Turing first proposed that machines could')">Alan Turing</button>
        <button class="chip" onclick="setPrompt('def fibonacci(n):')">Python Code</button>
      </div>
      <textarea id="prompt" placeholder="Enter your prompt...">The theory of relativity explains that</textarea>
      <div class="actions">
        <span id="status" style="font-size: 12px; color: var(--muted);">Ready</span>
        <button class="primary" id="run-btn" onclick="runGenerate()">Generate</button>
      </div>
    </div>

    <div class="stats-grid">
      <div class="stat-card">
        <div class="stat-label">Speed</div>
        <div class="stat-value green" id="s-speed">—</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Latency / Tok</div>
        <div class="stat-value" id="s-ms">—</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Tokens</div>
        <div class="stat-value" id="s-tokens">0</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Weights RAM</div>
        <div class="stat-value amber" id="s-ram">625 MB</div>
      </div>
    </div>

    <div class="card">
      <div style="font-size: 12px; color: var(--muted); margin-bottom: 8px; font-weight: 600;">LIVE STREAMING OUTPUT</div>
      <div class="output-box" id="output"><span style="color: var(--muted);">Click Generate to stream tokens from pure NumPy...</span></div>
    </div>
  </div>
</div>

<script>
const bind = (id, outId, fmt) => {
  const el = document.getElementById(id);
  const out = document.getElementById(outId);
  el.addEventListener('input', () => out.textContent = fmt(el.value));
};
bind('max_tokens', 'v-tokens', v => v);
bind('temperature', 'v-temp', v => parseFloat(v).toFixed(2));
bind('top_p', 'v-topp', v => parseFloat(v).toFixed(2));
bind('top_k', 'v-topk', v => v);
bind('rep_penalty', 'v-rep', v => parseFloat(v).toFixed(2));

document.getElementById('mode').addEventListener('change', e => {
  document.getElementById('s-ram').textContent = e.target.value === 'int8' ? '159 MB' : '625 MB';
});

function setPrompt(text) {
  document.getElementById('prompt').value = text;
}

async function runGenerate() {
  const btn = document.getElementById('run-btn');
  const status = document.getElementById('status');
  const out = document.getElementById('output');
  const prompt = document.getElementById('prompt').value;
  if (!prompt.trim()) return;

  btn.disabled = true;
  status.textContent = 'Running pure NumPy forward passes...';
  out.innerHTML = '';

  const pSpan = document.createElement('span');
  pSpan.className = 'prompt-echo';
  pSpan.textContent = prompt;
  out.appendChild(pSpan);

  const genSpan = document.createElement('span');
  out.appendChild(genSpan);

  const cursor = document.createElement('span');
  cursor.className = 'cursor';
  out.appendChild(cursor);

  const payload = {
    prompt,
    mode: document.getElementById('mode').value,
    max_tokens: parseInt(document.getElementById('max_tokens').value),
    temperature: parseFloat(document.getElementById('temperature').value),
    top_p: parseFloat(document.getElementById('top_p').value),
    top_k: parseInt(document.getElementById('top_k').value),
    repetition_penalty: parseFloat(document.getElementById('rep_penalty').value),
  };

  try {
    const resp = await fetch('/api/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream: true});
      const lines = buf.split('\n\n');
      buf = lines.pop();
      for (const block of lines) {
        if (!block.startsWith('data: ')) continue;
        const msg = JSON.parse(block.slice(6));
        if (msg.type === 'token') {
          genSpan.textContent += msg.delta;
        } else if (msg.type === 'done') {
          document.getElementById('s-speed').textContent = msg.tokens_per_sec.toFixed(2) + ' tok/s';
          document.getElementById('s-ms').textContent = msg.ms_per_token.toFixed(0) + ' ms';
          document.getElementById('s-tokens').textContent = msg.tokens_generated;
          document.getElementById('s-ram').textContent = msg.ram_mb + ' MB';
          status.textContent = msg.extra || 'Complete';
        }
      }
    }
  } catch (err) {
    status.textContent = 'Error: ' + err.message;
  } finally {
    cursor.remove();
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""


def serve_web_ui(
    weights: GPT2Weights,
    tokenizer: LocalGPT2Tokenizer,
    port: int = 8080,
    open_browser: bool = True,
) -> None:
    """Launch the zero-dependency streaming web playground for tinyinfer."""
    from tinyinfer.cli import stream_generate

    # Lazy-cached quantized/dequantized weights protected by a single-flight inference lock
    state: dict[str, Any] = {
        "q_draft": None,
        "int8_fp32": None,
    }
    infer_lock = threading.Lock()

    class TinyInferHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass  # Keep terminal clean

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = _HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/api/generate":
                self.send_response(404)
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length).decode("utf-8"))

            prompt = str(req.get("prompt", ""))
            mode = str(req.get("mode", "fp32_kv"))
            max_tokens = int(req.get("max_tokens", 40))
            temperature = float(req.get("temperature", 0.7))
            top_p = float(req.get("top_p", 0.9))
            top_k = int(req.get("top_k", 40))
            rep_penalty = float(req.get("repetition_penalty", 1.15))

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            def send_event(obj: dict[str, Any]) -> None:
                data = f"data: {json.dumps(obj)}\n\n".encode("utf-8")
                self.wfile.write(data)
                self.wfile.flush()

            with infer_lock:
                if mode == "speculative":
                    if state["q_draft"] is None:
                        state["q_draft"] = QuantizedGPT2Weights(weights)
                    res = speculative_generate_with_metrics(
                        prompt=prompt,
                        target_weights=weights,
                        draft_weights=state["q_draft"],
                        tokenizer=tokenizer,
                        max_new_tokens=max_tokens,
                        gamma=4,
                    )
                    completion = res["text"][len(prompt):]
                    send_event({"type": "token", "delta": completion})
                    n_tok = res["tokens_generated"]
                    ms_tok = (res["elapsed_sec"] / n_tok * 1000.0) if n_tok > 0 else 0.0
                    send_event({
                        "type": "done",
                        "tokens_generated": n_tok,
                        "tokens_per_sec": res["tokens_per_sec"],
                        "ms_per_token": ms_tok,
                        "ram_mb": 625,
                        "extra": (
                            f"Speculative: {res['acceptance_rate']:.0%} accepted "
                            f"({res['target_forward_calls']} target calls)"
                        ),
                    })
                else:
                    exec_w = weights
                    ram_mb = 625
                    if mode == "int8":
                        if state["q_draft"] is None:
                            state["q_draft"] = QuantizedGPT2Weights(weights)
                        exec_w = state["q_draft"]
                        ram_mb = 159

                    res = stream_generate(
                        prompt=prompt,
                        weights=exec_w,
                        tokenizer=tokenizer,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=rep_penalty,
                        stop_on_eos=True,
                        use_cache=True,
                        token_callback=lambda tok: send_event({"type": "token", "delta": tok}),
                    )
                    send_event({
                        "type": "done",
                        "tokens_generated": res["tokens_generated"],
                        "tokens_per_sec": res["tokens_per_sec"],
                        "ms_per_token": res["ms_per_token"],
                        "ram_mb": ram_mb,
                        "extra": f"Complete ({res['mode']})",
                    })

    url = f"http://localhost:{port}"
    server = ThreadingHTTPServer(("127.0.0.1", port), TinyInferHandler)
    print(f"\n[WEB UI] tinyinfer Playground running at {url}")
    print("[WEB UI] Press Ctrl+C to stop the server.\n")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[WEB UI] Shutting down server...")
        server.shutdown()
