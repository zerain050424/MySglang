"""Interactive HTML/SVG visualizer + headless Chromium PNG exporter for radix_story.

Generates a single self-contained HTML player (`out/radix_story.html`) aligned
with HeterCache's paper overview palette (Transient=blue, Shared=green,
Private=pink) and optionally renders pixel-identical static PNG frames
(`out/01.png`..`out/12.png`) via local Chromium headless shell.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Any

CHROME_CANDIDATES = (
    "/home/rain/.cache/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-linux64/chrome-headless-shell",
    "/home/rain/.cache/ms-playwright/chromium_headless_shell-1200/chrome-headless-shell-linux64/chrome-headless-shell",
    "/home/rain/.cache/ms-playwright/chromium-1228/chrome-linux64/chrome",
    shutil.which("chromium") or "",
    shutil.which("google-chrome") or "",
)


def find_chrome() -> str | None:
    for path in CHROME_CANDIDATES:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>HeterCache Radix Tree 演化演示</title>
<style>
  :root {
    --bg: #ffffff;
    --panel-bg: #f6f9fd;
    --panel-border: #4388dc;
    --card-bg: #ffffff;
    --card-border: #d5dfec;
    --text: #111827;
    --muted: #475569;
    --trans-fill: #c2d6f4;
    --trans-stroke: #1250a6;
    --trans-text: #0f2e66;
    --shared-fill: #c9e5c4;
    --shared-stroke: #315532;
    --shared-text: #193a1a;
    --priv-fill: #f0b9c4;
    --priv-stroke: #60363c;
    --priv-text: #4a1f26;
    --evict-fill: #fef2f2;
    --evict-stroke: #dc2626;
    --ghost-fill: #fff7ed;
    --ghost-stroke: #ea580c;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: #eef3f9;
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
      "Microsoft YaHei", "Noto Sans CJK SC", "SimHei", sans-serif;
  }
  body.export-mode {
    background: #ffffff;
    width: 1480px;
    height: 840px;
    overflow: hidden;
  }
  .shell {
    width: 1480px;
    margin: 14px auto;
    background: var(--bg);
    border: 1.5px solid var(--panel-border);
    border-radius: 12px;
    padding: 14px 16px 14px;
    box-shadow: 0 8px 28px rgba(15, 23, 42, 0.08);
  }
  body.export-mode .shell {
    margin: 0;
    width: 1480px;
    height: 840px;
    border-radius: 0;
    border: none;
    box-shadow: none;
    padding: 12px 16px;
    display: flex;
    flex-direction: column;
  }
  /* Header */
  .header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 8px 12px;
    background: #f4f8fd;
    border: 1.3px solid var(--panel-border);
    border-radius: 10px;
    margin-bottom: 10px;
  }
  .title-wrap {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }
  .frame-badge {
    flex-shrink: 0;
    background: #1d4ed8;
    color: #fff;
    font-weight: 700;
    font-size: 13.5px;
    padding: 4px 10px;
    border-radius: 999px;
    letter-spacing: 0.3px;
  }
  .frame-title {
    font-size: 18px;
    font-weight: 700;
    color: #0f172a;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .header-right {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-shrink: 0;
  }
  .legend {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 12.5px;
    font-weight: 600;
    background: #fff;
    border: 1px solid #d5dfec;
    border-radius: 8px;
    padding: 4px 10px;
  }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .dot {
    width: 11px; height: 11px; border-radius: 3px; display: inline-block;
    border: 1.4px solid transparent;
  }
  .dot.trans { background: var(--trans-fill); border-color: var(--trans-stroke); }
  .dot.struct { background: var(--shared-fill); border-color: var(--shared-stroke); }
  .dot.private { background: var(--priv-fill); border-color: var(--priv-stroke); }
  .clock-pill {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
    font-weight: 700;
    background: #fffbeb;
    color: #92400e;
    border: 1.2px solid #f59e0b;
    border-radius: 8px;
    padding: 4px 10px;
  }
  /* Interactive controls (hidden in export-mode) */
  .controls {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 7px 12px;
    background: #f8fafc;
    border: 1px solid #dbe4f0;
    border-radius: 9px;
    margin-bottom: 10px;
  }
  body.export-mode .controls { display: none; }
  .ctrl-btn {
    border: 1px solid #cbd5e1;
    background: #ffffff;
    color: #0f172a;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }
  .ctrl-btn:hover { background: #eff6ff; border-color: #4388dc; }
  .ctrl-btn.primary { background: #2563eb; color: #fff; border-color: #1d4ed8; }
  .ctrl-btn.primary:hover { background: #1d4ed8; }
  .timeline-dots {
    display: flex;
    align-items: center;
    gap: 5px;
    flex: 1;
    justify-content: center;
  }
  .tdot {
    width: 28px;
    height: 24px;
    border-radius: 6px;
    border: 1px solid #cbd5e1;
    background: #fff;
    font-size: 12px;
    font-weight: 700;
    color: #475569;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }
  .tdot.active {
    background: #2563eb;
    color: #fff;
    border-color: #1d4ed8;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.22);
  }
  .kbd-hint { font-size: 12px; color: #64748b; }

  /* Main 2-column grid */
  .main-grid {
    display: grid;
    grid-template-columns: 956px 1fr;
    gap: 12px;
    flex: 1;
    min-height: 0;
  }
  .left-col, .right-col {
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-height: 0;
  }
  .card {
    background: var(--card-bg);
    border: 1.3px solid var(--card-border);
    border-radius: 10px;
    padding: 10px 12px;
  }
  .card-title {
    font-size: 13.5px;
    font-weight: 700;
    color: #1e293b;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 6px;
  }
  .card-sub {
    font-size: 11.5px;
    font-weight: 500;
    color: #64748b;
  }
  .tree-card {
    background: var(--panel-bg);
    border: 1.3px solid #b9d2ee;
    flex: 1;
    display: flex;
    flex-direction: column;
  }
  #tree-svg {
    width: 100%;
    flex: 1;
    display: block;
    background: #ffffff;
    border: 1px solid #dce6f2;
    border-radius: 8px;
  }
  /* Evicted strip */
  .evict-card {
    background: #fffafa;
    border: 1.3px solid #f3c2c2;
    padding: 8px 12px;
  }
  .evict-list {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }
  .evict-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 10px;
    border-radius: 8px;
    background: #fef2f2;
    border: 1.3px dashed #dc2626;
    font-size: 12.2px;
    color: #7f1d1d;
  }
  .evict-chip .ev-name { font-weight: 700; }
  .evict-chip .ev-why {
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    background: #fee2e2;
    color: #991b1b;
  }
  .evict-chip.ghost-yes .ev-why {
    background: #ffedd5;
    color: #9a3412;
  }
  .evict-empty { font-size: 12.5px; color: #64748b; font-style: italic; }

  /* Ghost card */
  .ghost-card {
    background: #f4faf3;
    border: 1.3px solid #b5d5af;
    padding: 8px 12px;
  }
  #ghost-svg {
    width: 100%;
    height: 62px;
    display: block;
    background: #ffffff;
    border: 1px solid #d7e8d4;
    border-radius: 7px;
  }

  /* Right column cards */
  .cap-bar-bg {
    height: 18px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
    display: flex;
    border: 1px solid #cbd5e1;
    margin: 6px 0 8px;
  }
  .cap-seg { height: 100%; transition: width 0.2s ease; }
  .cap-seg.trans { background: #6b9ce6; }
  .cap-seg.struct { background: #66b868; }
  .cap-seg.private { background: #de7a93; }
  .cap-nums {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    font-size: 12px;
  }
  .cap-pill {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 4px 8px;
    border-radius: 6px;
    font-weight: 600;
  }
  .cap-pill.trans { background: #edf4fd; color: var(--trans-text); border: 1px solid #b5cff2; }
  .cap-pill.struct { background: #edf7ec; color: var(--shared-text); border: 1px solid #b6dbb3; }
  .cap-pill.private { background: #fdf0f4; color: var(--priv-text); border: 1px solid #e6b8c4; }

  .story-card {
    background: #fffbeb;
    border: 1.3px solid #e7cb7a;
  }
  .story-text {
    font-size: 13px;
    line-height: 1.52;
    color: #1e293b;
    margin: 0;
  }

  .pricing-card {
    flex: 1;
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  table.ptbl {
    width: 100%;
    border-collapse: collapse;
    font-size: 11.8px;
  }
  table.ptbl th {
    text-align: left;
    padding: 5px 6px;
    background: #f1f5f9;
    color: #334155;
    border-bottom: 1.2px solid #cbd5e1;
    font-weight: 700;
  }
  table.ptbl td {
    padding: 5px 6px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: middle;
  }
  .qtag {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 700;
  }
  .qtag.trans { background: var(--trans-fill); color: var(--trans-text); }
  .qtag.struct { background: var(--shared-fill); color: var(--shared-text); }
  .qtag.private { background: var(--priv-fill); color: var(--priv-text); }
  .status-pill {
    display: inline-block;
    white-space: nowrap;
    padding: 2px 6px;
    border-radius: 5px;
    font-size: 10.5px;
    font-weight: 700;
    background: #fee2e2;
    color: #991b1b;
  }
  .status-pill.ok { background: #ecfdf5; color: #166534; }
  .status-pill.stage0 { background: #eff6ff; color: #1d4ed8; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }

  /* Hover Inspector / Bottom Summary */
  .inspector-card {
    background: #f8fafc;
    border: 1.2px solid #cbd5e1;
    font-size: 12px;
    line-height: 1.45;
    color: #334155;
    min-height: 92px;
  }
  .insp-snippet {
    margin-top: 4px;
    padding: 5px 7px;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11px;
    color: #1e293b;
    max-height: 48px;
    overflow: hidden;
  }
  .node-g { cursor: pointer; }
  .node-g:hover .node-box { filter: brightness(0.96); stroke-width: 2.3; }
</style>
</head>
<body>
<div class="shell">
  <div class="header">
    <div class="title-wrap">
      <span class="frame-badge" id="frame-badge">01 / 12</span>
      <span class="frame-title" id="frame-title"></span>
    </div>
    <div class="header-right">
      <div class="legend">
        <span class="leg-item"><span class="dot trans"></span>Transient (Stage 0)</span>
        <span class="leg-item"><span class="dot struct"></span>Shared (Stage 1)</span>
        <span class="leg-item"><span class="dot private"></span>Private (Stage 1)</span>
      </div>
      <div class="clock-pill" id="clock-pill">t = 0s</div>
    </div>
  </div>

  <div class="controls">
    <button class="ctrl-btn" id="btn-first">⏮</button>
    <button class="ctrl-btn" id="btn-prev">◀ 上一帧</button>
    <button class="ctrl-btn primary" id="btn-play">▶ 自动播放</button>
    <button class="ctrl-btn" id="btn-next">下一帧 ▶</button>
    <button class="ctrl-btn" id="btn-last">⏭</button>
    <div class="timeline-dots" id="timeline-dots"></div>
    <span class="kbd-hint">快捷键: ← / → / Space</span>
  </div>

  <div class="main-grid">
    <div class="left-col">
      <div class="card tree-card">
        <div class="card-title">
          <span>统一物理 Radix Tree（横轴 = Token 深度，竖虚线 = 64-token Ghost Chunk 边界）</span>
          <span class="card-sub" id="tree-meta"></span>
        </div>
        <svg id="tree-svg" viewBox="0 0 928 452" preserveAspectRatio="xMidYMid meet"></svg>
      </div>

      <div class="card evict-card">
        <div class="card-title" style="margin-bottom:4px;">
          <span style="color:#991b1b;">本帧被淘汰节点（Evicted This Frame）</span>
          <span class="card-sub" id="evict-sub"></span>
        </div>
        <div class="evict-list" id="evict-list"></div>
      </div>

      <div class="card ghost-card">
        <div class="card-title" style="margin-bottom:4px;">
          <span style="color:#1f4520;">Ghost Queue（有界 FIFO 指纹带 · 0 KV 显存 · 仅非老化 Stage 0 淘汰写入）</span>
          <span class="card-sub" id="ghost-sub"></span>
        </div>
        <svg id="ghost-svg" viewBox="0 0 928 62" preserveAspectRatio="xMidYMid meet"></svg>
      </div>
    </div>

    <div class="right-col">
      <div class="card">
        <div class="card-title">
          <span>KV 缓存总占用（三队列堆叠水位）</span>
          <span class="mono" style="font-size:12.5px;font-weight:700;" id="cap-total">0 / 420 tok</span>
        </div>
        <div class="cap-bar-bg">
          <div class="cap-seg trans" id="bar-trans"></div>
          <div class="cap-seg struct" id="bar-struct"></div>
          <div class="cap-seg private" id="bar-private"></div>
        </div>
        <div class="cap-nums">
          <div class="cap-pill trans"><span>Transient</span><span class="mono" id="cnt-trans">0</span></div>
          <div class="cap-pill struct"><span>Shared</span><span class="mono" id="cnt-struct">0</span></div>
          <div class="cap-pill private"><span>Private</span><span class="mono" id="cnt-private">0</span></div>
        </div>
      </div>

      <div class="card story-card">
        <div class="card-title" style="margin-bottom:4px;">
          <span style="color:#78350f;">当帧演化机制解读</span>
          <span class="card-sub" id="event-tag"></span>
        </div>
        <p class="story-text" id="story-text"></p>
      </div>

      <div class="card pricing-card">
        <div class="card-title">
          <span>活跃叶子实时状态与 Stage 1 定价（Score = λ × Cost）</span>
          <span class="card-sub">按淘汰优先序排列</span>
        </div>
        <div style="overflow:auto;flex:1;">
          <table class="ptbl">
            <thead>
              <tr>
                <th>叶子节点</th>
                <th>队列</th>
                <th>λ (来源)</th>
                <th>Cost</th>
                <th>Score</th>
                <th>状态</th>
              </tr>
            </thead>
            <tbody id="pricing-body"></tbody>
          </table>
        </div>
      </div>

      <div class="card inspector-card" id="inspector-card">
        <div class="card-title" style="margin-bottom:2px;">
          <span id="insp-title">节点检查器（悬停左侧任意节点查看真实 Prompt 与会话统计）</span>
          <span class="card-sub" id="insp-meta"></span>
        </div>
        <div id="insp-body"></div>
      </div>
    </div>
  </div>
</div>

<script>
const STORY = __STORY_JSON__;
const params = new URLSearchParams(window.location.search);
const EXPORT_MODE = params.get("export") === "1";
if (EXPORT_MODE) document.body.classList.add("export-mode");

let curIdx = Math.max(0, Math.min(STORY.frames.length - 1, (parseInt(params.get("frame") || "1", 10) || 1) - 1));
let timer = null;

const COLORS = {
  trans: { fill: "#c2d6f4", stroke: "#1250a6", text: "#0f2e66", name: "Transient" },
  struct: { fill: "#c9e5c4", stroke: "#315532", text: "#193a1a", name: "Shared" },
  private: { fill: "#f0b9c4", stroke: "#60363c", text: "#4a1f26", name: "Private" },
};

const SVG_NS = "http://www.w3.org/2000/svg";
function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text !== null) node.textContent = text;
  return node;
}

function layoutTree(nodes) {
  // Stable top-to-bottom lane order by role order
  const roleOrder = { "Task-D": 0, "Burst-E": 1, "OneShot-C": 2, "Agent-B": 3, "Agent-A": 4 };
  const leaves = nodes.filter(n => n.leaf).sort((a, b) => {
    const ra = roleOrder[a.role] ?? 99, rb = roleOrder[b.role] ?? 99;
    return ra !== rb ? ra - rb : a.id - b.id;
  });
  const lane = new Map();
  leaves.forEach((n, i) => lane.set(n.id, i));
  let pending = nodes.filter(n => !n.leaf);
  let guard = 0;
  while (pending.length && guard++ < 50) {
    const rest = [];
    for (const n of pending) {
      const kids = nodes.filter(c => c.parent === n.id);
      if (kids.length && kids.every(k => lane.has(k.id))) {
        const avg = kids.reduce((s, k) => s + lane.get(k.id), 0) / kids.length;
        lane.set(n.id, avg);
      } else {
        rest.push(n);
      }
    }
    if (rest.length === pending.length) break;
    pending = rest;
  }
  return { lane, leaves };
}

function renderInspector(frame, node) {
  const title = document.getElementById("insp-title");
  const meta = document.getElementById("insp-meta");
  const body = document.getElementById("insp-body");
  if (!node) {
    if (frame.summary_note) {
      title.textContent = "本帧关键结论";
      meta.textContent = `Frame ${String(frame.idx).padStart(2, "0")} / ${STORY.frames.length}`;
      body.innerHTML = `<div style="color:#1e293b;font-weight:500;">${frame.summary_note}</div>`;
    } else {
      title.textContent = "节点检查器";
      meta.textContent = EXPORT_MODE ? `虚拟时钟 t=${frame.clock_s}s` : "悬停左侧节点查看详情";
      body.innerHTML = `<div style="color:#475569;">包含 <b>${frame.nodes.length}</b> 个活跃节点、<b>${frame.nodes.filter(n=>n.leaf).length}</b> 个可驱逐叶子、<b>${frame.ghost.length}</b> 个 Ghost 位置指纹。</div>`;
    }
    return;
  }
  const c = COLORS[node.tag];
  title.textContent = `${node.label}（${node.role} · ${c.name}）`;
  meta.textContent = `tok [${node.start}, ${node.start + node.n}) · ${node.n} tok`;
  const parts = [];
  parts.push(`<b>共享会话数</b>: ${node.share} &nbsp;|&nbsp; <b>跨会话复用</b>: ${node.cross}`);
  if (node.leaf) {
    const gapsStr = node.gaps && node.gaps.length ? `[${node.gaps.join(", ")}]s` : "无";
    const lifeStr = node.life ? `${node.life}s` : "未武装(<3样本)";
    parts.push(`<b>间隔 gaps</b>: ${gapsStr} &nbsp;|&nbsp; <b>L_life</b>: ${lifeStr}`);
  }
  body.innerHTML = `<div>${parts.join(" &nbsp;|&nbsp; ")}</div><div class="insp-snippet">"${node.text_preview}"</div>`;
}

function renderFrame(index) {
  curIdx = index;
  const f = STORY.frames[index];

  document.getElementById("frame-badge").textContent = `${String(f.idx).padStart(2, "0")} / ${STORY.frames.length}`;
  document.getElementById("frame-title").textContent = f.title;
  document.getElementById("clock-pill").textContent = `t = ${f.clock_s.toLocaleString()} s`;
  document.getElementById("story-text").textContent = f.subtitle;
  document.getElementById("event-tag").textContent = f.event_badge || "";
  document.getElementById("tree-meta").textContent = `活跃节点: ${f.nodes.length} · 叶子: ${f.nodes.filter(n => n.leaf).length}`;

  // Capacity bar
  document.getElementById("cap-total").textContent = `${f.resident} / ${f.cap} tok (${Math.round((f.resident / f.cap) * 100)}%)`;
  document.getElementById("bar-trans").style.width = `${(f.counts.trans / f.cap) * 100}%`;
  document.getElementById("bar-struct").style.width = `${(f.counts.struct / f.cap) * 100}%`;
  document.getElementById("bar-private").style.width = `${(f.counts.private / f.cap) * 100}%`;
  document.getElementById("cnt-trans").textContent = `${f.counts.trans}t`;
  document.getElementById("cnt-struct").textContent = `${f.counts.struct}t`;
  document.getElementById("cnt-private").textContent = `${f.counts.private}t`;

  // Timeline dots
  document.querySelectorAll(".tdot").forEach((d, i) => d.classList.toggle("active", i === index));

  // ---- Draw Radix Tree SVG ----
  const svg = document.getElementById("tree-svg");
  svg.innerHTML = "";
  const W = 928, H = 452;
  const PAD_L = 132, PAD_R = 26, PAD_T = 42, PAD_B = 26;
  const X_MAX = f.x_max || 256;
  const xScale = tok => PAD_L + (tok / X_MAX) * (W - PAD_L - PAD_R);

  // Shared Head shading [0, H_N]
  const hEnd = f.shared_head_len || 107;
  svg.appendChild(el("rect", {
    x: xScale(0), y: PAD_T - 12, width: xScale(hEnd) - xScale(0), height: H - PAD_T - PAD_B + 14,
    fill: "#c9e5c4", opacity: "0.18"
  }));
  svg.appendChild(el("text", {
    x: (xScale(0) + xScale(hEnd)) / 2, y: 20, "text-anchor": "middle",
    "font-size": 11.5, "font-weight": "700", fill: "#275328"
  }, `共享头部区 (0–${hEnd} tok)`));

  // Ghost 64-token vertical chunk boundaries
  for (let b = 0; b <= X_MAX; b += f.bound) {
    const gx = xScale(b);
    svg.appendChild(el("line", {
      x1: gx, y1: PAD_T - 10, x2: gx, y2: H - PAD_B + 6,
      stroke: b === 0 ? "#94a3b8" : "#cbd5e1",
      "stroke-width": b === 0 ? 1.2 : 1,
      "stroke-dasharray": b === 0 ? "" : "4 4"
    }));
    svg.appendChild(el("text", {
      x: gx, y: H - 7, "text-anchor": "middle", "font-size": 11, fill: "#64748b",
      "font-family": "ui-monospace, monospace"
    }, `${b}t`));
  }

  if (f.nodes.length === 0) {
    svg.appendChild(el("text", {
      x: W / 2, y: H / 2, "text-anchor": "middle", "font-size": 18,
      "font-weight": "700", fill: "#94a3b8"
    }, "缓存已清空（Resident = 0 tokens）"));
  } else {
    const { lane, leaves } = layoutTree(f.nodes);
    const numLanes = Math.max(leaves.length, 1);
    const usableH = H - PAD_T - PAD_B - 18;
    const laneStep = Math.min(88, usableH / Math.max(numLanes, 1));
    const startY = PAD_T + (usableH - (numLanes - 1) * laneStep) / 2 + 8;
    const yOf = l => startY + l * laneStep;

    // Root node on the left
    const rootChildren = f.nodes.filter(n => n.parent === null);
    const rootY = rootChildren.length
      ? rootChildren.reduce((s, n) => s + yOf(lane.get(n.id)), 0) / rootChildren.length
      : H / 2;
    const rootX = 88;

    // Compute box geometry for every node (guarantee min width for short segments without overlapping siblings)
    const boxMap = new Map();
    const sortedByStart = [...f.nodes].sort((a, b) => a.start - b.start);
    for (const n of sortedByStart) {
      let x0 = xScale(n.start);
      const x1Raw = xScale(n.start + n.n);
      // Respect parent's right edge if parent was stretched
      if (n.parent !== null && boxMap.has(n.parent)) {
        const pb = boxMap.get(n.parent);
        x0 = Math.max(x0, pb.x1 + 14);
      }
      const w = Math.max(x1Raw - x0 - 4, 62);
      const y = yOf(lane.get(n.id));
      boxMap.set(n.id, { x0: x0 + 2, x1: x0 + 2 + w, w, y, h: 48 });
    }

    // Draw smooth Bézier edges FIRST (behind nodes)
    for (const n of f.nodes) {
      const b = boxMap.get(n.id);
      if (n.parent === null) {
        const mx = (rootX + 20 + b.x0) / 2;
        svg.appendChild(el("path", {
          d: `M ${rootX + 20} ${rootY} C ${mx} ${rootY}, ${mx} ${b.y}, ${b.x0} ${b.y}`,
          fill: "none", stroke: "#64748b", "stroke-width": 2.0
        }));
      } else if (boxMap.has(n.parent)) {
        const pb = boxMap.get(n.parent);
        const mx = (pb.x1 + b.x0) / 2;
        svg.appendChild(el("path", {
          d: `M ${pb.x1} ${pb.y} C ${mx} ${pb.y}, ${mx} ${b.y}, ${b.x0} ${b.y}`,
          fill: "none", stroke: "#64748b", "stroke-width": 2.0
        }));
      }
    }

    // Draw root pill
    svg.appendChild(el("circle", {
      cx: rootX, cy: rootY, r: 20, fill: "#e2e8f0", stroke: "#334155", "stroke-width": 1.6
    }));
    svg.appendChild(el("text", {
      x: rootX, y: rootY + 4, "text-anchor": "middle", "font-size": 12.5, "font-weight": "700", fill: "#0f172a"
    }, "root"));

    // Lane role labels on the far left
    for (const lf of leaves) {
      const y = yOf(lane.get(lf.id));
      svg.appendChild(el("text", {
        x: 10, y: y + 4, "text-anchor": "start", "font-size": 12, "font-weight": "700", fill: "#334155"
      }, lf.role));
    }

    // Draw nodes
    for (const n of f.nodes) {
      const b = boxMap.get(n.id);
      const c = COLORS[n.tag];
      const g = el("g", { class: "node-g" });
      g.addEventListener("mouseenter", () => renderInspector(f, n));
      g.addEventListener("mouseleave", () => renderInspector(f, null));

      const rectAttrs = {
        class: "node-box",
        x: b.x0, y: b.y - b.h / 2, width: b.w, height: b.h, rx: 8,
        fill: c.fill, stroke: c.stroke, "stroke-width": n.is_new || n.promoted ? 2.2 : 1.5
      };
      if (n.status_alert) {
        rectAttrs.stroke = "#dc2626";
        rectAttrs["stroke-dasharray"] = "5 3";
      }
      g.appendChild(el("rect", rectAttrs));

      // Main label inside node
      const cx = b.x0 + b.w / 2;
      const shareStr = n.tag === "struct" && n.share ? ` ×${n.share}` : "";
      const mainLabel = b.w < 82 ? n.short_label : `${n.label}${shareStr}`;
      g.appendChild(el("text", {
        x: cx, y: b.y - 3, "text-anchor": "middle",
        "font-size": b.w < 88 ? 10.5 : 12, "font-weight": "700", fill: c.text
      }, mainLabel));

      const subText = `${c.name} · ${n.n}t`;
      g.appendChild(el("text", {
        x: cx, y: b.y + 13, "text-anchor": "middle",
        "font-size": b.w < 88 ? 9.5 : 10.5, fill: c.text, opacity: "0.88"
      }, subText));

      // Floating state transition pill on top-right
      let badgeText = "", badgeBg = "", badgeFg = "#fff";
      if (n.status_alert) {
        badgeText = n.status_alert; badgeBg = "#dc2626";
      } else if (n.is_split) {
        badgeText = "✂ Split"; badgeBg = "#d97706";
      } else if (n.promoted) {
        badgeText = `↑ ${c.name}`; badgeBg = n.tag === "struct" ? "#15803d" : "#be185d";
      } else if (n.is_new) {
        badgeText = "NEW"; badgeBg = "#2563eb";
      }
      if (badgeText) {
        const bw = Math.max(36, badgeText.length * 7.2 + 12);
        const bx = b.x1 - bw - 2;
        const by = b.y - b.h / 2 - 11;
        g.appendChild(el("rect", {
          x: bx, y: by, width: bw, height: 17, rx: 8.5, fill: badgeBg
        }));
        g.appendChild(el("text", {
          x: bx + bw / 2, y: by + 12, "text-anchor": "middle",
          "font-size": 9.8, "font-weight": "700", fill: badgeFg
        }, badgeText));
      }
      svg.appendChild(g);
    }
  }

  // ---- Evicted strip ----
  const evList = document.getElementById("evict-list");
  evList.innerHTML = "";
  document.getElementById("evict-sub").textContent = f.evicted.length ? `共释放 ${f.evicted.reduce((s, e) => s + e.n, 0)} tok` : "本帧无容量淘汰";
  if (!f.evicted.length) {
    evList.innerHTML = `<span class="evict-empty">无节点被驱逐</span>`;
  } else {
    for (const ev of f.evicted) {
      const div = document.createElement("div");
      div.className = "evict-chip" + (ev.wrote_ghost ? " ghost-yes" : "");
      div.innerHTML = `<span class="ev-name">${ev.label} (${ev.n}t)</span><span class="ev-why">${ev.why_label}</span>`;
      evList.appendChild(div);
    }
  }

  // ---- Ghost SVG ----
  const gsvg = document.getElementById("ghost-svg");
  gsvg.innerHTML = "";
  document.getElementById("ghost-sub").textContent = f.ghost.length ? `活跃边界指纹: ${f.ghost.length} 处` : "当前为空";
  for (let b = 0; b <= X_MAX; b += f.bound) {
    const gx = xScale(b);
    gsvg.appendChild(el("line", {
      x1: gx, y1: 4, x2: gx, y2: 58, stroke: "#d7e8d4", "stroke-dasharray": "3 3"
    }));
  }
  gsvg.appendChild(el("line", { x1: PAD_L, y1: 38, x2: W - PAD_R, y2: 38, stroke: "#94a3b8", "stroke-width": 1.2 }));
  if (!f.ghost.length) {
    gsvg.appendChild(el("text", {
      x: (PAD_L + W - PAD_R) / 2, y: 31, "text-anchor": "middle", "font-size": 12.5, fill: "#64748b", "font-style": "italic"
    }, "（Ghost Queue 当前为空 — 仅未复用 Stage 0 瞬态节点被淘汰时写入）"));
  } else {
    for (const g of f.ghost) {
      const gx = xScale(g.pos);
      gsvg.appendChild(el("polygon", {
        points: `${gx},29 ${gx + 9},38 ${gx},47 ${gx - 9},38`,
        fill: "#fb923c", stroke: "#c2410c", "stroke-width": 1.4
      }));
      const lbl = `@${g.pos}: ${g.owners.join(" / ")}`;
      const pw = Math.max(88, lbl.length * 6.8 + 14);
      gsvg.appendChild(el("rect", {
        x: gx - pw / 2, y: 6, width: pw, height: 19, rx: 9.5,
        fill: "#fff7ed", stroke: "#ea580c", "stroke-width": 1.1
      }));
      gsvg.appendChild(el("text", {
        x: gx, y: 19, "text-anchor": "middle", "font-size": 11, "font-weight": "700", fill: "#9a3412"
      }, lbl));
    }
  }

  // ---- Pricing table ----
  const tbody = document.getElementById("pricing-body");
  tbody.innerHTML = "";
  const leafRows = f.nodes.filter(n => n.leaf).sort((a, b) => {
    const pa = a.stage0_pri ?? 9, pb = b.stage0_pri ?? 9;
    if (pa !== pb) return pa - pb;
    return (a.score ?? 0) - (b.score ?? 0);
  });
  if (!leafRows.length) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:#94a3b8;padding:16px;">无存活叶子节点</td></tr>`;
  } else {
    for (const n of leafRows) {
      const tr = document.createElement("tr");
      const c = COLORS[n.tag];
      const stCls = n.status_alert ? "" : (n.stage0_pri < 2 ? "stage0" : "ok");
      const stTxt = n.status_alert || (n.stage0_pri === 0 ? "Stage 0 老化" : (n.stage0_pri === 1 ? "Stage 0 瞬态" : "Stage 1 保护"));
      tr.innerHTML = `
        <td><b>${n.label}</b><div style="font-size:10.5px;color:#64748b;">${n.role}</div></td>
        <td><span class="qtag ${n.tag}">${c.name}</span></td>
        <td class="mono">${n.lam.toFixed(4)} <span style="color:#64748b;">(${n.lam_src})</span></td>
        <td class="mono">${n.factor.toFixed(3)}</td>
        <td class="mono"><b>${n.score.toFixed(4)}</b></td>
        <td><span class="status-pill ${stCls}">${stTxt}</span></td>
      `;
      tbody.appendChild(tr);
    }
  }

  renderInspector(f, null);
}

// Build timeline dots
const dotsWrap = document.getElementById("timeline-dots");
STORY.frames.forEach((f, i) => {
  const b = document.createElement("button");
  b.className = "tdot";
  b.textContent = String(f.idx).padStart(2, "0");
  b.title = `${String(f.idx).padStart(2, "0")} · ${f.title}`;
  b.addEventListener("click", () => { stopPlay(); renderFrame(i); });
  dotsWrap.appendChild(b);
});

function stopPlay() {
  if (timer) { clearInterval(timer); timer = null; }
  document.getElementById("btn-play").textContent = "▶ 自动播放";
}
function togglePlay() {
  if (timer) { stopPlay(); return; }
  document.getElementById("btn-play").textContent = "⏸ 暂停";
  timer = setInterval(() => {
    renderFrame((curIdx + 1) % STORY.frames.length);
  }, 2200);
}

document.getElementById("btn-first").addEventListener("click", () => { stopPlay(); renderFrame(0); });
document.getElementById("btn-prev").addEventListener("click", () => { stopPlay(); renderFrame(Math.max(0, curIdx - 1)); });
document.getElementById("btn-next").addEventListener("click", () => { stopPlay(); renderFrame(Math.min(STORY.frames.length - 1, curIdx + 1)); });
document.getElementById("btn-last").addEventListener("click", () => { stopPlay(); renderFrame(STORY.frames.length - 1); });
document.getElementById("btn-play").addEventListener("click", togglePlay);

window.addEventListener("keydown", e => {
  if (e.key === "ArrowRight") { stopPlay(); renderFrame(Math.min(STORY.frames.length - 1, curIdx + 1)); }
  else if (e.key === "ArrowLeft") { stopPlay(); renderFrame(Math.max(0, curIdx - 1)); }
  else if (e.key === " ") { e.preventDefault(); togglePlay(); }
});

renderFrame(curIdx);
</script>
</body>
</html>
"""


def write_interactive_html(story_data: dict[str, Any], out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    html_path = os.path.join(out_dir, "radix_story.html")
    json_blob = json.dumps(story_data, ensure_ascii=False)
    html_out = HTML_TEMPLATE.replace("__STORY_JSON__", json_blob)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_out)
    return html_path


def export_png_frames(html_path: str, num_frames: int, out_dir: str) -> list[str]:
    chrome = find_chrome()
    if chrome is None:
        raise RuntimeError("No headless Chromium binary found to export PNG frames.")
    os.makedirs("/tmp/chrome-prof-radix", exist_ok=True)
    env = dict(os.environ, HOME="/tmp", XDG_CONFIG_HOME="/tmp", XDG_CACHE_HOME="/tmp")
    out_paths: list[str] = []
    for idx in range(1, num_frames + 1):
        png_path = os.path.join(out_dir, f"{idx:02d}.png")
        url = f"file://{os.path.abspath(html_path)}?export=1&frame={idx}"
        subprocess.run(
            [
                chrome,
                "--headless",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-crash-reporter",
                "--no-crashpad",
                "--user-data-dir=/tmp/chrome-prof-radix",
                "--hide-scrollbars",
                "--window-size=1480,840",
                "--force-device-scale-factor=2",
                f"--screenshot={png_path}",
                url,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        out_paths.append(png_path)
    return out_paths
