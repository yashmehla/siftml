"""FastAPI local web UI for exploring siftml benchmark results and failure cases."""

from __future__ import annotations

import json
import threading
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <script>
    try {
      if (localStorage.getItem('siftml-mode') === 'light') {
        document.documentElement.setAttribute('data-mode', 'light');
      }
    } catch {
      // Keep the default dark mode when storage is blocked.
    }
  </script>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>siftml — Model Arena &amp; Error Diagnostics</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@1&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg: #080708;
      --surface: #0e0c0d;
      --surface-2: #151113;
      --surface-3: #1e171a;
      --border: rgba(255, 255, 255, 0.1);
      --border-strong: rgba(190, 18, 60, 0.55);
      --text: #ffffff;
      --text-soft: #d6ced2;
      --muted: #8a7e83;
      --accent: #9f1239;
      --accent-bright: #e11d48;
      --accent-soft: rgba(159, 18, 57, 0.14);
    }
    html[data-mode="light"] {
      --bg: #ffffff;
      --surface: #fcfbfc;
      --surface-2: #f6f2f4;
      --surface-3: #ede5e8;
      --border: rgba(12, 9, 10, 0.11);
      --border-strong: rgba(136, 19, 55, 0.45);
      --text: #0a0809;
      --text-soft: #2e2428;
      --muted: #6d5e64;
      --accent: #881337;
      --accent-bright: #9f1239;
      --accent-soft: rgba(136, 19, 55, 0.08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      font-size: 13.5px;
      font-variant-numeric: tabular-nums;
      -webkit-font-smoothing: antialiased;
    }
    .mono {
      font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 30;
      background: color-mix(in srgb, var(--bg) 88%, transparent);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
    }
    .header-inner {
      max-width: 1320px;
      margin: 0 auto;
      padding: 12px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }
    .brand {
      display: flex;
      align-items: baseline;
      gap: 12px;
    }
    .wordmark {
      font-family: "Instrument Serif", "Newsreader", Georgia, serif;
      font-style: italic;
      font-weight: 400;
      font-size: 27px;
      line-height: 1;
      letter-spacing: -0.02em;
      color: var(--text);
    }
    .wordmark-dot {
      color: var(--accent-bright);
    }
    .nav-divider {
      color: var(--border);
      font-size: 16px;
      user-select: none;
    }
    .nav-scope {
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 11.5px;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--muted);
    }
    .header-right {
      display: flex;
      align-items: center;
      gap: 14px;
    }
    .meta-text {
      color: var(--muted);
      font-size: 12px;
    }
    .icon-btn {
      width: 32px;
      height: 32px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      display: grid;
      place-items: center;
      cursor: pointer;
      transition: border-color .15s, background .15s;
    }
    .icon-btn:hover {
      border-color: var(--border-strong);
      background: var(--surface-2);
    }
    main {
      max-width: 1320px;
      margin: 0 auto;
      padding: 22px 24px 48px;
      display: grid;
      gap: 18px;
    }
    .stat-strip {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
    }
    @media (max-width: 820px) {
      .stat-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .stat-cell {
      padding: 16px 20px;
      border-right: 1px solid var(--border);
      position: relative;
    }
    .stat-cell:last-child { border-right: 0; }
    .stat-cell.lead {
      border-top: 2px solid var(--accent-bright);
    }
    .k-label {
      font-family: "JetBrains Mono", ui-monospace, monospace;
      color: var(--muted);
      font-size: 10.5px;
      font-weight: 500;
      text-transform: uppercase;
      letter-spacing: 0.09em;
    }
    .k-val {
      font-size: 22px;
      font-weight: 600;
      letter-spacing: -0.025em;
      margin-top: 6px;
      line-height: 1.2;
    }
    .k-sub {
      color: var(--muted);
      font-size: 11.5px;
      margin-top: 4px;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: 1.15fr 1fr;
      gap: 18px;
    }
    @media (max-width: 960px) {
      .grid-2 { grid-template-columns: 1fr; }
    }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 18px 20px;
    }
    .panel-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      padding-bottom: 12px;
      margin-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }
    h2 {
      font-size: 13px;
      font-weight: 600;
      letter-spacing: 0.01em;
      margin: 0;
    }
    .tag {
      display: inline-flex;
      align-items: center;
      padding: 2px 7px;
      border-radius: 4px;
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 11px;
      font-weight: 500;
      background: var(--surface-2);
      color: var(--text-soft);
      border: 1px solid var(--border);
    }
    .tag.accent {
      background: var(--accent-soft);
      color: var(--accent-bright);
      border-color: var(--border-strong);
    }
    .tag.solid {
      background: var(--accent);
      color: #ffffff;
      border-color: var(--accent);
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
    }
    th, td {
      text-align: left;
      padding: 9px 10px;
      border-bottom: 1px solid var(--border);
    }
    th {
      font-family: "JetBrains Mono", ui-monospace, monospace;
      color: var(--muted);
      font-weight: 500;
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.07em;
    }
    tbody tr:last-child td { border-bottom: 0; }
    tbody tr:hover { background: var(--surface-2); }
    tr.winner td:first-child {
      box-shadow: inset 3px 0 0 var(--accent-bright);
    }
    tr.winner { background: var(--accent-soft); }
    .score-cell {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .mini-track {
      width: 64px;
      height: 4px;
      border-radius: 2px;
      background: var(--surface-3);
      overflow: hidden;
    }
    .mini-fill {
      height: 100%;
      background: var(--accent-bright);
    }
    .bar-row {
      display: grid;
      grid-template-columns: 128px 1fr 64px;
      gap: 10px;
      align-items: center;
      margin: 8px 0;
      font-size: 12px;
    }
    .bar-track {
      background: var(--surface-3);
      height: 6px;
      border-radius: 2px;
      overflow: hidden;
    }
    .bar-fill {
      background: var(--accent-bright);
      height: 100%;
    }
    .cm-cell {
      text-align: center !important;
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-weight: 600;
      font-size: 12px;
    }
    svg.chart {
      width: 100%;
      height: 230px;
      display: block;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 6px;
    }
    .code-wrap {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px 12px;
    }
    .code-text {
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 12px;
      color: var(--text);
      overflow-x: auto;
      white-space: nowrap;
    }
    .copy-btn {
      background: var(--surface-3);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 5px;
      padding: 5px 10px;
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 11px;
      font-weight: 500;
      cursor: pointer;
      flex-shrink: 0;
    }
    .copy-btn:hover {
      border-color: var(--border-strong);
      background: var(--accent);
      color: #ffffff;
    }
    .controls-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      padding-bottom: 14px;
      margin-bottom: 16px;
      border-bottom: 1px solid var(--border);
    }
    .tabs {
      display: inline-flex;
      border-radius: 6px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      padding: 2px;
      gap: 2px;
    }
    button.tab {
      background: transparent;
      color: var(--muted);
      border: 0;
      padding: 5px 12px;
      border-radius: 4px;
      cursor: pointer;
      font-size: 12px;
      font-weight: 500;
    }
    button.tab.active {
      color: #ffffff;
      background: var(--accent);
    }
    .search-input {
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 11px;
      font-size: 12.5px;
      min-width: 230px;
      outline: none;
    }
    .search-input:focus { border-color: var(--border-strong); }
    .failures-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(295px, 1fr));
      gap: 12px;
    }
    .fail-card {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 12px;
      display: grid;
      gap: 10px;
    }
    .fail-card:hover { border-color: var(--border-strong); }
    .img-pair {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .img-pair img {
      width: 100%;
      aspect-ratio: 1 / 1;
      object-fit: cover;
      border-radius: 4px;
      border: 1px solid var(--border);
      display: block;
    }
    .caption {
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 10px;
      color: var(--muted);
      margin-top: 4px;
    }
    .kv-list {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 4px 10px;
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 11px;
      color: var(--text-soft);
      padding-top: 6px;
      border-top: 1px solid var(--border);
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div class="brand">
        <span class="wordmark">siftml<span class="wordmark-dot">.</span></span>
        <span class="nav-divider">/</span>
        <span class="nav-scope" id="meta-badge">initializing</span>
      </div>
      <div class="header-right">
        <span class="meta-text mono" id="split-info"></span>
        <button class="icon-btn" onclick="toggleMode()" aria-label="Switch contrast mode" title="Switch display mode">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
            <circle cx="12" cy="12" r="4"></circle>
            <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"></path>
          </svg>
        </button>
      </div>
    </div>
  </header>

  <main>
    <section class="stat-strip">
      <div class="stat-cell lead">
        <div class="k-label">Selected Winner</div>
        <div class="k-val mono" id="kpi-winner">—</div>
        <div class="k-sub" id="kpi-winner-sub">Candidate pool</div>
      </div>
      <div class="stat-cell">
        <div class="k-label" id="kpi-metric-label">Primary Score</div>
        <div class="k-val mono" id="kpi-score">—</div>
        <div class="k-sub" id="kpi-acc-sub">Holdout split</div>
      </div>
      <div class="stat-cell">
        <div class="k-label">Inference p50</div>
        <div class="k-val mono" id="kpi-latency">—</div>
        <div class="k-sub" id="kpi-size-sub">Serialized artifact</div>
      </div>
      <div class="stat-cell">
        <div class="k-label">Error / Disagreement</div>
        <div class="k-val mono" id="kpi-failures">—</div>
        <div class="k-sub">Flagged validation cases</div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2>Model Evaluation Matrix</h2>
        <span class="tag" id="winner-note">ranked</span>
      </div>
      <div style="overflow-x:auto;"><table id="lb-table"></table></div>
    </section>

    <section class="grid-2">
      <div class="panel" id="extra-panel">
        <div class="panel-head">
          <h2 id="extra-title">Diagnostics</h2>
        </div>
        <div id="extra-body"></div>
      </div>
      <div class="panel" style="display:grid;gap:14px;align-content:start;">
        <div class="panel-head" style="margin-bottom:0;">
          <h2>Latency vs. Score Frontier</h2>
          <span class="meta-text mono" id="tradeoff-info">hover point</span>
        </div>
        <svg id="tradeoff-svg" class="chart" viewBox="0 0 520 230"></svg>
        <div>
          <div class="k-label" style="margin-bottom:6px;">Downstream Compression</div>
          <div class="code-wrap">
            <span class="code-text" id="handoff-cmd">uvx crushml run best_model.pkl</span>
            <button class="copy-btn" onclick="copyHandoff(this)">copy</button>
          </div>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="controls-row">
        <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;">
          <h2>Error &amp; Disagreement Inspector</h2>
          <div class="tabs">
            <button class="tab active" onclick="showTab('failures', this)">Misclassified</button>
            <button class="tab" onclick="showTab('disagreements', this)">Disagreements</button>
          </div>
        </div>
        <input class="search-input" id="filter-input" type="search" placeholder="Filter label, file, or model..." oninput="renderCards(ACTIVE_TAB)" />
      </div>
      <div id="explorer-grid" class="failures-grid"></div>
    </section>
  </main>

  <script>
    let DATA = null;
    let ACTIVE_TAB = 'failures';

    function toggleMode() {
      const root = document.documentElement;
      if (root.getAttribute('data-mode') === 'light') {
        root.removeAttribute('data-mode');
      } else {
        root.setAttribute('data-mode', 'light');
      }
      try {
        localStorage.setItem('siftml-mode', root.getAttribute('data-mode') || 'dark');
      } catch {
        // Switching modes still works for this page.
      }
      if (DATA) renderTradeoff();
    }

    async function load() {
      const res = await fetch('/api/results');
      DATA = await res.json();
      document.getElementById('meta-badge').textContent = `${DATA.modality} / ${DATA.task}`;
      document.getElementById('split-info').textContent = `train=${DATA.n_train} val=${DATA.n_val} · ${DATA.run_id}`;

      const top = DATA.leaderboard[0] || {};
      document.getElementById('kpi-winner').textContent = DATA.winner;
      document.getElementById('kpi-winner-sub').textContent = `${DATA.leaderboard.length} candidates benchmarked`;
      document.getElementById('kpi-metric-label').textContent = DATA.primary_metric.toUpperCase();
      document.getElementById('kpi-score').textContent = top[DATA.primary_metric] ?? '—';
      document.getElementById('kpi-acc-sub').textContent = top.accuracy !== undefined ? `accuracy ${top.accuracy}` : `rmse ${top.rmse ?? '—'}`;
      document.getElementById('kpi-latency').textContent = top.p50_ms !== undefined ? `${top.p50_ms} ms` : '—';
      document.getElementById('kpi-size-sub').textContent = top.size_kb !== undefined ? `${top.size_kb} KB serialized` : '';
      document.getElementById('kpi-failures').textContent = `${DATA.failures.length} / ${DATA.disagreements.length}`;
      document.getElementById('handoff-cmd').textContent = `uvx crushml run ${DATA.best_model_path}`;

      renderLeaderboard();
      renderExtras();
      renderTradeoff();
      renderCards('failures');
    }

    function renderLeaderboard() {
      const tbl = document.getElementById('lb-table');
      const isClf = DATA.task === 'classification';
      const cols = isClf
        ? ['model','f1_macro','accuracy','roc_auc','ece','p50_ms','size_kb','train_seconds']
        : ['model','r2','rmse','mae','p50_ms','size_kb','train_seconds'];
      const primary = DATA.primary_metric;
      const maxVal = Math.max(...DATA.leaderboard.map(r => Math.max(Number(r[primary] ?? 0), 0)), 1e-6);

      const thead = '<thead><tr>' + cols.map(c => `<th>${c.replace('_',' ')}</th>`).join('') + '</tr></thead>';
      const tbody = '<tbody>' + DATA.leaderboard.map((r, i) => {
        return `<tr class="${i===0?'winner':''}">` + cols.map(c => {
          const val = r[c] ?? '—';
          if (c === 'model') {
            return `<td class="mono"><strong>${val}</strong> ${i===0?'<span class="tag solid" style="margin-left:6px;">top</span>':''}</td>`;
          }
          if (c === primary && typeof val === 'number') {
            const pct = Math.max(4, Math.min(100, Math.round((Math.max(val, 0) / Math.max(maxVal, 1)) * 100)));
            return `<td class="mono"><div class="score-cell"><strong>${val}</strong><div class="mini-track"><div class="mini-fill" style="width:${pct}%"></div></div></div></td>`;
          }
          return `<td class="mono">${val}</td>`;
        }).join('') + '</tr>';
      }).join('') + '</tbody>';
      tbl.innerHTML = thead + tbody;
    }

    function renderExtras() {
      const body = document.getElementById('extra-body');
      if (DATA.feature_importances && DATA.feature_importances.length) {
        document.getElementById('extra-title').textContent = 'Permutation Feature Importance';
        const maxImp = Math.max(...DATA.feature_importances.map(x => Math.abs(x.importance_mean)), 1e-6);
        body.innerHTML = DATA.feature_importances.slice(0, 9).map(f => {
          const w = Math.max(3, Math.round((Math.abs(f.importance_mean) / maxImp) * 100));
          return `<div class="bar-row mono"><span>${f.feature}</span><div class="bar-track"><div class="bar-fill" style="width:${w}%"></div></div><span>${f.importance_mean}</span></div>`;
        }).join('');
      } else if (DATA.leaderboard[0]?.confusion_matrix) {
        document.getElementById('extra-title').textContent = `Confusion Matrix · ${DATA.winner}`;
        const cm = DATA.leaderboard[0].confusion_matrix;
        const names = DATA.class_names;
        const maxCount = Math.max(...cm.flat(), 1);
        let html = '<table><thead><tr><th>Actual \\ Pred</th>' + names.map(n => `<th style="text-align:center;">${n}</th>`).join('') + '</tr></thead><tbody>';
        cm.forEach((row, r) => {
          html += `<tr><th class="mono">${names[r]}</th>` + row.map((v, c) => {
            const alpha = (0.08 + (v / maxCount) * 0.55).toFixed(2);
            const bg = r === c ? `rgba(159, 18, 57, ${alpha})` : `rgba(255, 255, 255, ${(v / maxCount * 0.12).toFixed(2)})`;
            return `<td class="cm-cell" style="background:${bg};">${v}</td>`;
          }).join('') + '</tr>';
        });
        body.innerHTML = html + '</tbody></table>';
      }
    }

    function renderTradeoff() {
      const svg = document.getElementById('tradeoff-svg');
      const rows = DATA.leaderboard || [];
      if (!rows.length) return;
      const primary = DATA.primary_metric;
      const lats = rows.map(r => Math.max(Number(r.p50_ms) || 0.001, 0.001));
      const minLat = Math.min(...lats);
      const maxLat = Math.max(...lats);
      const latPad = Math.max((maxLat - minLat) * 0.14, 0.01);
      const xLo = Math.max(0, minLat - latPad);
      const xHi = maxLat + latPad;

      const scores = rows.map(r => Number(r[primary] ?? 0));
      const sMin = Math.min(...scores);
      const sMax = Math.max(...scores);
      const sSpread = Math.max(sMax - sMin, 0.04);
      const minS = sMin - sSpread * 0.2;
      const maxS = Math.min(1.0, sMax + sSpread * 0.2);
      const spanS = Math.max(maxS - minS, 0.04);

      const L = 54, R = 496, T = 26, B = 192;
      const W = R - L, H = B - T;
      const toX = (v) => L + ((v - xLo) / Math.max(xHi - xLo, 1e-6)) * W;
      const toY = (v) => B - ((v - minS) / spanS) * H;

      const isLight = document.documentElement.getAttribute('data-mode') === 'light';
      const gridColor = isLight ? 'rgba(10,8,9,0.08)' : 'rgba(255,255,255,0.08)';
      const axisColor = isLight ? 'rgba(10,8,9,0.22)' : 'rgba(255,255,255,0.22)';
      const labelColor = isLight ? '#2e2428' : '#e6dde1';
      const mutedColor = isLight ? '#6d5e64' : '#8a7e83';

      let out = `<text x="${L}" y="16" fill="${mutedColor}" font-family="JetBrains Mono, monospace" font-size="10">${primary.toUpperCase()} vs p50 ms</text>`;
      for (let i = 0; i <= 3; i++) {
        const frac = i / 3;
        const yv = minS + frac * spanS;
        const py = B - frac * H;
        out += `<line x1="${L}" y1="${py.toFixed(1)}" x2="${R}" y2="${py.toFixed(1)}" stroke="${gridColor}" stroke-dasharray="2 3" />`;
        out += `<text x="${L - 7}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" fill="${mutedColor}" font-family="JetBrains Mono, monospace" font-size="10">${yv.toFixed(2)}</text>`;
      }
      for (let i = 0; i <= 3; i++) {
        const frac = i / 3;
        const xv = xLo + frac * (xHi - xLo);
        const px = L + frac * W;
        out += `<line x1="${px.toFixed(1)}" y1="${T}" x2="${px.toFixed(1)}" y2="${B}" stroke="${gridColor}" stroke-dasharray="2 3" />`;
        out += `<text x="${px.toFixed(1)}" y="${B + 15}" text-anchor="middle" fill="${mutedColor}" font-family="JetBrains Mono, monospace" font-size="10">${xv.toFixed(2)}ms</text>`;
      }
      out += `<line x1="${L}" y1="${T}" x2="${L}" y2="${B}" stroke="${axisColor}" />`;
      out += `<line x1="${L}" y1="${B}" x2="${R}" y2="${B}" stroke="${axisColor}" />`;

      const pts = rows.map((r, idx) => ({
        r,
        idx,
        x: toX(Math.max(Number(r.p50_ms) || 0.001, 0.001)),
        y: toY(Number(r[primary] ?? 0)),
      })).sort((a, b) => a.x - b.x);

      const placed = [];
      const offsets = [-14, 18, -28, 32];
      pts.forEach(p => {
        const anchorEnd = p.x > (R - 110);
        let chosenDy = offsets[0];
        for (const dy of offsets) {
          const ly = p.y + dy;
          if (ly < T + 10 || ly > B - 6) continue;
          const lx = anchorEnd ? p.x - 10 : p.x + 10;
          const collides = placed.some(q => Math.abs(q.x - lx) < 105 && Math.abs(q.y - ly) < 16);
          if (!collides) { chosenDy = dy; break; }
        }
        const ly = Math.max(T + 10, Math.min(B - 6, p.y + chosenDy));
        const lx = anchorEnd ? p.x - 10 : p.x + 10;
        placed.push({ x: lx, y: ly });

        const fill = p.idx === 0 ? '#e11d48' : (isLight ? '#0a0809' : '#ffffff');
        const ring = p.idx === 0 ? `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="10" fill="rgba(225,29,72,0.18)" />` : '';
        out += `<line x1="${p.x.toFixed(1)}" y1="${p.y.toFixed(1)}" x2="${lx.toFixed(1)}" y2="${(ly - 3).toFixed(1)}" stroke="${axisColor}" stroke-width="1" />`;
        out += `<g style="cursor:pointer" onmouseenter="showTradeoffInfo(${p.idx})">`;
        out += `${ring}<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="5" fill="${fill}" stroke="${isLight ? '#ffffff' : '#0e0c0d'}" stroke-width="1.5" />`;
        out += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchorEnd ? 'end' : 'start'}" fill="${labelColor}" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="${p.idx === 0 ? '600' : '400'}">${p.r.model}</text>`;
        out += `</g>`;
      });
      svg.innerHTML = out;
    }

    function showTradeoffInfo(idx) {
      const r = (DATA.leaderboard || [])[idx];
      if (!r) return;
      const primary = DATA.primary_metric;
      document.getElementById('tradeoff-info').textContent =
        `${r.model} · ${primary}=${r[primary]} · p50=${r.p50_ms}ms`;
    }

    function showTab(kind, btn) {
      ACTIVE_TAB = kind;
      document.querySelectorAll('button.tab').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderCards(kind);
    }

    function renderCards(kind) {
      const grid = document.getElementById('explorer-grid');
      const query = (document.getElementById('filter-input').value || '').trim().toLowerCase();
      const items = (DATA[kind] || []).filter(item => {
        if (!query) return true;
        return JSON.stringify(item).toLowerCase().includes(query);
      });
      if (!items.length) {
        grid.innerHTML = '<div class="meta-text mono">No matching samples.</div>';
        return;
      }
      grid.innerHTML = items.map(item => {
        const imgs = item.image_b64 ? `
          <div class="img-pair">
            <div><img src="${item.image_b64}" alt="input" /><div class="caption">${item.file || item.sample_id}</div></div>
            <div><img src="${item.saliency_b64}" alt="saliency" /><div class="caption">occlusion saliency</div></div>
          </div>` : '';
        const votes = Object.entries(item.model_votes || {}).map(([m, v]) => `<div>${m}: <strong>${v}</strong></div>`).join('');
        const feats = item.features ? `<div class="meta-text mono" style="font-size:11px;">${Object.entries(item.features).map(([k,v]) => `${k}=${typeof v === 'number' ? Number(v).toFixed(3) : v}`).join(' · ')}</div>` : '';
        const head = item.predicted !== undefined
          ? `<div style="display:flex;flex-wrap:wrap;gap:6px;"><span class="tag">actual:${item.actual}</span><span class="tag solid">pred:${item.predicted}</span>${item.confidence ? `<span class="tag accent">p=${item.confidence}</span>` : ''}</div>`
          : `<div style="display:flex;flex-wrap:wrap;gap:6px;"><span class="tag">actual:${item.actual}</span><span class="tag accent">#${item.sample_id}</span></div>`;
        return `<div class="fail-card">${head}${imgs}<div class="kv-list">${votes}</div>${feats}</div>`;
      }).join('');
    }

    async function copyHandoff(btn) {
      const txt = document.getElementById('handoff-cmd').textContent;
      try {
        await navigator.clipboard.writeText(txt);
        btn.textContent = 'copied';
        setTimeout(() => { btn.textContent = 'copy'; }, 1400);
      } catch {}
    }

    load();
  </script>
</body>
</html>
"""


def create_app(results_path: Path) -> FastAPI:
    """Create the FastAPI application serving a benchmark results.json file."""
    app = FastAPI(title="siftml Dashboard", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return DASHBOARD_HTML

    @app.get("/api/results", response_class=JSONResponse)
    def get_results() -> dict[str, Any]:
        return json.loads(results_path.read_text(encoding="utf-8"))

    return app


def serve_dashboard(
    results_path: Path,
    host: str = "127.0.0.1",
    port: int = 8484,
    open_browser: bool = True,
) -> None:
    """Start the local dashboard server."""
    app = create_app(results_path)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
