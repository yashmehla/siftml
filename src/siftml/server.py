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
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>siftml — Model Arena & Failure Explorer</title>
  <style>
    :root {
      --bg: #070709;
      --bg-glow: radial-gradient(ellipse 80% 50% at 50% -10%, rgba(136, 19, 55, 0.28), transparent 70%);
      --surface: #0f0d10;
      --surface-2: #171216;
      --surface-3: #20181e;
      --border: rgba(255, 255, 255, 0.09);
      --border-strong: rgba(190, 18, 60, 0.45);
      --text: #ffffff;
      --text-soft: #d4ccd0;
      --muted: #93868c;
      --accent: #be123c;
      --accent-bright: #fb7185;
      --accent-soft: rgba(190, 18, 60, 0.16);
      --accent-deep: #4c0519;
      --good: #ffffff;
      --good-bg: rgba(255, 255, 255, 0.1);
      --shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
    }
    html[data-mode="light"] {
      --bg: #ffffff;
      --bg-glow: radial-gradient(ellipse 80% 50% at 50% -10%, rgba(136, 19, 55, 0.09), transparent 70%);
      --surface: #fcfafb;
      --surface-2: #f6f1f3;
      --surface-3: #efe6e9;
      --border: rgba(15, 10, 12, 0.1);
      --border-strong: rgba(136, 19, 55, 0.45);
      --text: #0a0809;
      --text-soft: #2e2428;
      --muted: #6e5d64;
      --accent: #881337;
      --accent-bright: #9f1239;
      --accent-soft: rgba(136, 19, 55, 0.09);
      --accent-deep: #4c0519;
      --good: #0a0809;
      --good-bg: rgba(10, 8, 9, 0.07);
      --shadow: 0 12px 32px rgba(24, 10, 16, 0.08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Inter", ui-sans-serif, system-ui, -apple-system, sans-serif;
      background: var(--bg);
      background-image: var(--bg-glow);
      background-attachment: fixed;
      color: var(--text);
      line-height: 1.5;
      font-variant-numeric: tabular-nums;
      -webkit-font-smoothing: antialiased;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 20;
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      background: color-mix(in srgb, var(--bg) 82%, transparent);
      border-bottom: 1px solid var(--border);
    }
    .header-inner {
      max-width: 1280px;
      margin: 0 auto;
      padding: 14px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .logo-mark {
      width: 30px;
      height: 30px;
      border-radius: 8px;
      background: linear-gradient(135deg, var(--accent), var(--accent-deep));
      border: 1px solid rgba(255, 255, 255, 0.18);
      display: grid;
      place-items: center;
      color: #ffffff;
      font-weight: 800;
      font-size: 14px;
      letter-spacing: -0.04em;
      box-shadow: 0 6px 18px rgba(136, 19, 55, 0.35);
    }
    .brand-name {
      font-size: 17px;
      font-weight: 700;
      letter-spacing: -0.03em;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 500;
      background: var(--surface-2);
      color: var(--text-soft);
      border: 1px solid var(--border);
    }
    .pill.accent {
      background: var(--accent-soft);
      color: var(--accent-bright);
      border-color: var(--border-strong);
    }
    .pill.solid {
      background: var(--accent);
      color: #ffffff;
      border-color: transparent;
    }
    .header-right {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .meta-text {
      color: var(--muted);
      font-size: 12.5px;
    }
    .icon-btn {
      width: 34px;
      height: 34px;
      border-radius: 9px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      display: grid;
      place-items: center;
      cursor: pointer;
      transition: border-color .15s, background .15s, transform .15s;
    }
    .icon-btn:hover {
      border-color: var(--border-strong);
      background: var(--surface-3);
      transform: translateY(-1px);
    }
    main {
      max-width: 1280px;
      margin: 0 auto;
      padding: 26px 24px 48px;
      display: grid;
      gap: 20px;
    }
    .bento-4 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 14px;
    }
    .bento-2 {
      display: grid;
      grid-template-columns: 1.25fr 1fr;
      gap: 20px;
    }
    @media (max-width: 920px) {
      .bento-2 { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 20px;
      box-shadow: var(--shadow);
    }
    .card.highlight {
      border-color: var(--border-strong);
      background: linear-gradient(160deg, var(--accent-soft), var(--surface) 55%);
    }
    .kpi-label {
      color: var(--muted);
      font-size: 11.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: .08em;
    }
    .kpi-val {
      font-size: 26px;
      font-weight: 700;
      letter-spacing: -0.03em;
      margin-top: 8px;
      line-height: 1.15;
    }
    .kpi-sub {
      color: var(--muted);
      font-size: 12.5px;
      margin-top: 6px;
    }
    .section-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }
    h2 {
      font-size: 15px;
      font-weight: 650;
      letter-spacing: -0.015em;
      margin: 0;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    th, td {
      text-align: left;
      padding: 11px 12px;
      border-bottom: 1px solid var(--border);
    }
    th {
      color: var(--muted);
      font-weight: 600;
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: .06em;
    }
    tbody tr {
      transition: background .12s;
    }
    tbody tr:hover {
      background: var(--surface-2);
    }
    tr.winner {
      background: var(--accent-soft);
    }
    .score-cell {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .mini-track {
      width: 68px;
      height: 6px;
      border-radius: 999px;
      background: var(--surface-3);
      overflow: hidden;
    }
    .mini-fill {
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--accent), var(--accent-bright));
    }
    .controls-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 16px;
    }
    .tabs {
      display: inline-flex;
      padding: 4px;
      border-radius: 10px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      gap: 4px;
    }
    button.tab {
      background: transparent;
      color: var(--muted);
      border: 0;
      padding: 7px 14px;
      border-radius: 7px;
      cursor: pointer;
      font-size: 12.5px;
      font-weight: 600;
      transition: background .15s, color .15s;
    }
    button.tab.active {
      color: #ffffff;
      background: var(--accent);
    }
    .search-input {
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 8px 12px;
      font-size: 13px;
      min-width: 220px;
      outline: none;
    }
    .search-input:focus {
      border-color: var(--border-strong);
    }
    .failures-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(305px, 1fr));
      gap: 14px;
    }
    .fail-card {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
      display: grid;
      gap: 12px;
      transition: border-color .15s, transform .15s;
    }
    .fail-card:hover {
      border-color: var(--border-strong);
      transform: translateY(-2px);
    }
    .img-pair {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .img-pair img {
      width: 100%;
      aspect-ratio: 1 / 1;
      object-fit: cover;
      border-radius: 8px;
      border: 1px solid var(--border);
      display: block;
    }
    .caption {
      font-size: 11px;
      color: var(--muted);
      text-align: center;
      margin-top: 4px;
    }
    .code-wrap {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
    }
    .code-text {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12.5px;
      color: var(--text);
      overflow-x: auto;
      white-space: nowrap;
    }
    .copy-btn {
      background: var(--accent);
      color: #ffffff;
      border: 0;
      border-radius: 7px;
      padding: 6px 12px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      flex-shrink: 0;
    }
    .copy-btn:hover {
      filter: brightness(1.12);
    }
    .bar-row {
      display: grid;
      grid-template-columns: 130px 1fr 62px;
      gap: 10px;
      align-items: center;
      margin: 8px 0;
      font-size: 12.5px;
    }
    .bar-track {
      background: var(--surface-3);
      height: 8px;
      border-radius: 999px;
      overflow: hidden;
    }
    .bar-fill {
      background: linear-gradient(90deg, var(--accent), var(--accent-bright));
      height: 100%;
      border-radius: 999px;
    }
    svg.chart {
      width: 100%;
      height: 230px;
      display: block;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 12px;
    }
    .cm-cell {
      text-align: center !important;
      font-weight: 600;
      border-radius: 6px;
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div class="brand">
        <div class="logo-mark">S</div>
        <span class="brand-name">siftml</span>
        <span class="pill accent" id="meta-badge">loading</span>
      </div>
      <div class="header-right">
        <span class="meta-text" id="split-info"></span>
        <button class="icon-btn" id="mode-btn" onclick="toggleMode()" aria-label="Switch contrast mode" title="Switch display mode">
          <svg id="mode-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="4"></circle>
            <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"></path>
          </svg>
        </button>
      </div>
    </div>
  </header>

  <main>
    <section class="bento-4">
      <div class="card highlight">
        <div class="kpi-label">Winning Model</div>
        <div class="kpi-val" id="kpi-winner">—</div>
        <div class="kpi-sub" id="kpi-winner-sub">Ranked by primary metric</div>
      </div>
      <div class="card">
        <div class="kpi-label" id="kpi-metric-label">Primary Score</div>
        <div class="kpi-val" id="kpi-score">—</div>
        <div class="kpi-sub" id="kpi-acc-sub">Validation split</div>
      </div>
      <div class="card">
        <div class="kpi-label">Winner p50 Latency</div>
        <div class="kpi-val" id="kpi-latency">—</div>
        <div class="kpi-sub" id="kpi-size-sub">Per-sample inference</div>
      </div>
      <div class="card">
        <div class="kpi-label">Flagged Errors / Disagreements</div>
        <div class="kpi-val" id="kpi-failures">—</div>
        <div class="kpi-sub">Inspectable below</div>
      </div>
    </section>

    <section class="card">
      <div class="section-head">
        <h2>Model Leaderboard</h2>
        <span class="pill" id="winner-note">Sorted by performance</span>
      </div>
      <div style="overflow-x:auto;"><table id="lb-table"></table></div>
    </section>

    <section class="bento-2">
      <div class="card" id="extra-panel">
        <div class="section-head">
          <h2 id="extra-title">Model Diagnostics</h2>
        </div>
        <div id="extra-body"></div>
      </div>
      <div class="card" style="display:grid;gap:14px;align-content:start;">
        <div class="section-head" style="margin-bottom:0;">
          <h2>Speed vs. Score Frontier</h2>
          <span class="meta-text">Top-left is faster &amp; stronger</span>
        </div>
        <svg id="tradeoff-svg" class="chart" viewBox="0 0 520 230"></svg>
        <div id="tradeoff-info" class="meta-text" style="min-height:18px;">Hover any model point to inspect latency &amp; score.</div>
        <div>
          <div class="kpi-label" style="margin-bottom:8px;">Next Stage — Compress &amp; Ship</div>
          <div class="code-wrap">
            <span class="code-text" id="handoff-cmd">uvx crushml run best_model.pkl</span>
            <button class="copy-btn" onclick="copyHandoff(this)">Copy</button>
          </div>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="controls-row">
        <div>
          <h2 style="margin-bottom:8px;">Failure &amp; Disagreement Explorer</h2>
          <div class="tabs">
            <button class="tab active" onclick="showTab('failures', this)">Misclassified / Top Errors</button>
            <button class="tab" onclick="showTab('disagreements', this)">Model Disagreements</button>
          </div>
        </div>
        <input class="search-input" id="filter-input" type="search" placeholder="Filter by label, file, or model..." oninput="renderCards(ACTIVE_TAB)" />
      </div>
      <div id="explorer-grid" class="failures-grid"></div>
    </section>
  </main>

  <script>
    let DATA = null;
    let ACTIVE_TAB = 'failures';

    function toggleMode() {
      const root = document.documentElement;
      const next = root.getAttribute('data-mode') === 'light' ? 'dark' : 'light';
      if (next === 'light') {
        root.setAttribute('data-mode', 'light');
      } else {
        root.removeAttribute('data-mode');
      }
      if (DATA) renderTradeoff();
    }

    async function load() {
      const res = await fetch('/api/results');
      DATA = await res.json();
      document.getElementById('meta-badge').textContent = `${DATA.modality} · ${DATA.task}`;
      document.getElementById('split-info').textContent = `Train ${DATA.n_train} · Val ${DATA.n_val} · ${DATA.run_id}`;

      const top = DATA.leaderboard[0] || {};
      document.getElementById('kpi-winner').textContent = DATA.winner;
      document.getElementById('kpi-winner-sub').textContent = `Out of ${DATA.leaderboard.length} candidate models`;
      document.getElementById('kpi-metric-label').textContent = DATA.primary_metric.toUpperCase();
      document.getElementById('kpi-score').textContent = top[DATA.primary_metric] ?? '—';
      document.getElementById('kpi-acc-sub').textContent = top.accuracy !== undefined ? `Accuracy ${top.accuracy}` : `RMSE ${top.rmse ?? '—'}`;
      document.getElementById('kpi-latency').textContent = top.p50_ms !== undefined ? `${top.p50_ms} ms` : '—';
      document.getElementById('kpi-size-sub').textContent = top.size_kb !== undefined ? `Artifact ${top.size_kb} KB` : '';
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
            return `<td><strong>${val}</strong> ${i===0?'<span class="pill solid" style="margin-left:6px;">winner</span>':''}</td>`;
          }
          if (c === primary && typeof val === 'number') {
            const pct = Math.max(4, Math.min(100, Math.round((Math.max(val, 0) / Math.max(maxVal, 1)) * 100)));
            return `<td><div class="score-cell"><strong>${val}</strong><div class="mini-track"><div class="mini-fill" style="width:${pct}%"></div></div></div></td>`;
          }
          return `<td>${val}</td>`;
        }).join('') + '</tr>';
      }).join('') + '</tbody>';
      tbl.innerHTML = thead + tbody;
    }

    function renderExtras() {
      const body = document.getElementById('extra-body');
      if (DATA.feature_importances && DATA.feature_importances.length) {
        document.getElementById('extra-title').textContent = 'Top Permutation Importances';
        const maxImp = Math.max(...DATA.feature_importances.map(x => Math.abs(x.importance_mean)), 1e-6);
        body.innerHTML = DATA.feature_importances.slice(0, 9).map(f => {
          const w = Math.max(3, Math.round((Math.abs(f.importance_mean) / maxImp) * 100));
          return `<div class="bar-row"><span>${f.feature}</span><div class="bar-track"><div class="bar-fill" style="width:${w}%"></div></div><span>${f.importance_mean}</span></div>`;
        }).join('');
      } else if (DATA.leaderboard[0]?.confusion_matrix) {
        document.getElementById('extra-title').textContent = `Confusion Matrix · ${DATA.winner}`;
        const cm = DATA.leaderboard[0].confusion_matrix;
        const names = DATA.class_names;
        const maxCount = Math.max(...cm.flat(), 1);
        let html = '<table><thead><tr><th>Actual \\ Pred</th>' + names.map(n => `<th style="text-align:center;">${n}</th>`).join('') + '</tr></thead><tbody>';
        cm.forEach((row, r) => {
          html += `<tr><th>${names[r]}</th>` + row.map((v, c) => {
            const alpha = (0.08 + (v / maxCount) * 0.52).toFixed(2);
            const bg = r === c ? `rgba(190, 18, 60, ${alpha})` : `rgba(255, 255, 255, ${(v / maxCount * 0.14).toFixed(2)})`;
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
      const gridColor = isLight ? 'rgba(10,8,9,0.09)' : 'rgba(255,255,255,0.09)';
      const axisColor = isLight ? 'rgba(10,8,9,0.22)' : 'rgba(255,255,255,0.22)';
      const labelColor = isLight ? '#2e2428' : '#e6dde1';
      const mutedColor = isLight ? '#6e5d64' : '#93868c';

      let out = `<text x="${L}" y="16" fill="${mutedColor}" font-size="11">${primary.toUpperCase()} vs p50 Latency (ms)</text>`;
      for (let i = 0; i <= 3; i++) {
        const frac = i / 3;
        const yv = minS + frac * spanS;
        const py = B - frac * H;
        out += `<line x1="${L}" y1="${py.toFixed(1)}" x2="${R}" y2="${py.toFixed(1)}" stroke="${gridColor}" stroke-dasharray="3 3" />`;
        out += `<text x="${L - 7}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" fill="${mutedColor}" font-size="10">${yv.toFixed(2)}</text>`;
      }
      for (let i = 0; i <= 3; i++) {
        const frac = i / 3;
        const xv = xLo + frac * (xHi - xLo);
        const px = L + frac * W;
        out += `<line x1="${px.toFixed(1)}" y1="${T}" x2="${px.toFixed(1)}" y2="${B}" stroke="${gridColor}" stroke-dasharray="3 3" />`;
        out += `<text x="${px.toFixed(1)}" y="${B + 15}" text-anchor="middle" fill="${mutedColor}" font-size="10">${xv.toFixed(2)} ms</text>`;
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

        const fill = p.idx === 0 ? '#be123c' : (isLight ? '#0a0809' : '#ffffff');
        const ring = p.idx === 0 ? `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="11" fill="rgba(190,18,60,0.22)" />` : '';
        out += `<line x1="${p.x.toFixed(1)}" y1="${p.y.toFixed(1)}" x2="${lx.toFixed(1)}" y2="${(ly - 3).toFixed(1)}" stroke="${axisColor}" stroke-width="1" />`;
        out += `<g style="cursor:pointer" onmouseenter="showTradeoffInfo(${p.idx})">`;
        out += `${ring}<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="6" fill="${fill}" stroke="${isLight ? '#ffffff' : '#0f0d10'}" stroke-width="1.5" />`;
        out += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchorEnd ? 'end' : 'start'}" fill="${labelColor}" font-size="11" font-weight="${p.idx === 0 ? '700' : '500'}">${p.r.model}</text>`;
        out += `</g>`;
      });
      svg.innerHTML = out;
    }

    function showTradeoffInfo(idx) {
      const r = (DATA.leaderboard || [])[idx];
      if (!r) return;
      const primary = DATA.primary_metric;
      document.getElementById('tradeoff-info').textContent =
        `${r.model} · ${primary} ${r[primary]} · p50 ${r.p50_ms} ms · ${r.size_kb} KB`;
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
        grid.innerHTML = '<div class="meta-text">No matching samples in this view.</div>';
        return;
      }
      grid.innerHTML = items.map(item => {
        const imgs = item.image_b64 ? `
          <div class="img-pair">
            <div><img src="${item.image_b64}" alt="input" /><div class="caption">Input (${item.file || item.sample_id})</div></div>
            <div><img src="${item.saliency_b64}" alt="saliency" /><div class="caption">Occlusion Saliency</div></div>
          </div>` : '';
        const votes = Object.entries(item.model_votes || {}).map(([m, v]) => `<span class="pill">${m}: ${v}</span>`).join(' ');
        const feats = item.features ? `<div class="meta-text">${Object.entries(item.features).map(([k,v]) => `${k}=${typeof v === 'number' ? Number(v).toFixed(3) : v}`).join(' · ')}</div>` : '';
        const head = item.predicted !== undefined
          ? `<div style="display:flex;flex-wrap:wrap;gap:6px;"><span class="pill">actual: ${item.actual}</span><span class="pill solid">pred: ${item.predicted}</span>${item.confidence ? `<span class="pill accent">conf: ${item.confidence}</span>` : ''}</div>`
          : `<div style="display:flex;flex-wrap:wrap;gap:6px;"><span class="pill">actual: ${item.actual}</span><span class="pill accent">sample #${item.sample_id}</span></div>`;
        return `<div class="fail-card">${head}${imgs}<div style="display:flex;flex-wrap:wrap;gap:6px;">${votes}</div>${feats}</div>`;
      }).join('');
    }

    async function copyHandoff(btn) {
      const txt = document.getElementById('handoff-cmd').textContent;
      try {
        await navigator.clipboard.writeText(txt);
        btn.textContent = 'Copied';
        setTimeout(() => { btn.textContent = 'Copy'; }, 1400);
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
