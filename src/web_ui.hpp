// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
// AUTO-GENERATED from src/web_ui.html — edit src/web_ui.html and run `make`.
#pragma once

namespace nem {

inline constexpr const char *LUTCORE_WEB_UI_HTML = R"LUTCORE_UI(
<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>lutcore · Local AI</title>
<style>
:root, [data-theme="dark"] {
  --bg: #080b0e;
  --sidebar: #0c1015;
  --surface: #11171e;
  --surface-2: #161f28;
  --surface-hover: #1b2530;
  --border: #1e2833;
  --border-2: #2b3948;
  --text: #edf3f8;
  --muted: #8a9aa9;
  --muted-2: #5d6c7b;
  --accent: #38bdf8;
  --accent-hover: #22ace8;
  --accent-soft: rgba(56, 189, 248, 0.13);
  --accent-border: rgba(56, 189, 248, 0.34);
  --accent-text: #7dd3fc;
  --btn-ink: #04131c;
  --user-bg: #151e27;
  --user-border: #253342;
  --code-bg: #06090c;
  --danger: #f87171;
  --shadow: 0 2px 10px rgba(0, 0, 0, 0.35);
}
[data-theme="light"] {
  --bg: #ffffff;
  --sidebar: #f4f8f5;
  --surface: #ffffff;
  --surface-2: #eef5f0;
  --surface-hover: #e5f1ea;
  --border: #e1ebe4;
  --border-2: #cadcd1;
  --text: #16221c;
  --muted: #586c61;
  --muted-2: #82968b;
  --accent: #34b885;
  --accent-hover: #29a374;
  --accent-soft: #e6f7ef;
  --accent-border: #b6e6cf;
  --accent-text: #167650;
  --btn-ink: #072217;
  --user-bg: #f1f6f3;
  --user-border: #dce8e0;
  --code-bg: #f6faf7;
  --danger: #dc2626;
  --shadow: 0 2px 10px rgba(16, 40, 28, 0.05);
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { height: 100%; overflow: hidden; }
::selection { background: var(--accent); color: var(--btn-ink); }
body {
  background: var(--bg);
  color: var(--text);
  font: 14px/1.55 system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  font-variant-numeric: tabular-nums;
  height: 100dvh;
}
button, input, textarea { font: inherit; color: inherit; }
button:focus-visible, input:focus-visible, textarea:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

/* 3-Column App Shell */
.app {
  display: grid;
  grid-template-columns: 248px minmax(0, 1fr) 280px;
  height: 100dvh;
  width: 100%;
  overflow: hidden;
}
.app.tel-hidden { grid-template-columns: 248px minmax(0, 1fr) 0px; }
.app.tel-hidden .telemetry { border-left: none; overflow: hidden; opacity: 0; pointer-events: none; }

/* Left Sidebar */
.sidebar {
  background: var(--sidebar);
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  min-height: 0;
  z-index: 30;
}
.sb-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 14px 16px;
  height: 56px;
  flex-shrink: 0;
}
.brand {
  display: flex;
  align-items: center;
  gap: 9px;
  font-weight: 750;
  font-size: 16px;
  letter-spacing: -0.02em;
}
.brand-logo {
  width: 24px;
  height: 24px;
  color: var(--accent);
  display: grid;
  place-items: center;
  flex-shrink: 0;
}
[data-theme="light"] .brand-logo { color: var(--text); }
.brand-logo svg { width: 20px; height: 20px; }
.ver-pill {
  font-size: 11px;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent-text);
  border: 1px solid var(--accent-border);
}
.new-chat-btn {
  margin: 2px 14px 14px;
  height: 38px;
  border-radius: 10px;
  background: var(--surface);
  border: 1px solid var(--border-2);
  color: var(--text);
  font-weight: 600;
  font-size: 13px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  box-shadow: var(--shadow);
  transition: border-color .15s, background .15s;
}
.new-chat-btn:hover { border-color: var(--accent); background: var(--surface-hover); }
.sb-scroll {
  flex: 1;
  overflow-y: auto;
  padding: 0 12px 12px;
  display: flex;
  flex-direction: column;
  gap: 18px;
}
.sb-sec-title {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted-2);
  padding: 0 6px 6px;
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.chat-list, .doc-list { display: flex; flex-direction: column; gap: 3px; }
.chat-item, .doc-item {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 7px 9px;
  border-radius: 8px;
  font-size: 13px;
  color: var(--muted);
  cursor: pointer;
  border: 1px solid transparent;
  transition: background .12s, color .12s;
  min-width: 0;
}
.chat-item:hover, .doc-item:hover { background: var(--surface-hover); color: var(--text); }
.chat-item.active {
  background: var(--accent-soft);
  color: var(--text);
  font-weight: 600;
  border-color: var(--accent-border);
}
.chat-item .ci-title, .doc-item .di-name {
  flex: 1;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.ci-del, .di-del {
  background: none;
  border: none;
  color: var(--muted-2);
  cursor: pointer;
  font-size: 14px;
  line-height: 1;
  padding: 2px 4px;
  border-radius: 4px;
  opacity: 0;
}
.chat-item:hover .ci-del, .doc-item:hover .di-del, .chat-item.active .ci-del { opacity: 1; }
.ci-del:hover, .di-del:hover { color: var(--danger); }
.doc-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--accent);
  flex-shrink: 0;
}
.doc-meta {
  font-size: 11px;
  color: var(--muted-2);
  flex-shrink: 0;
}
.add-docs-btn {
  margin-top: 6px;
  width: 100%;
  height: 36px;
  border-radius: 9px;
  background: transparent;
  border: 1px dashed var(--border-2);
  color: var(--muted);
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  transition: border-color .15s, color .15s, background .15s;
}
.add-docs-btn:hover { border-color: var(--accent); color: var(--accent-text); background: var(--accent-soft); }
.doc-status {
  margin-top: 6px;
  font-size: 11.5px;
  color: var(--muted);
  padding: 0 4px;
  min-height: 16px;
  line-height: 1.35;
}
.doc-status.err { color: var(--danger); }
.pf-box {
  display: flex;
  flex-direction: column;
  gap: 7px;
  padding: 11px 14px;
  border-radius: 10px;
  background: var(--surface);
  border: 1px solid var(--accent-border);
  max-width: 460px;
}
.pf-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text);
}
.pf-eta { color: var(--accent-text); font-weight: 700; }
.pf-sub { font-size: 11.5px; color: var(--muted); }
.pf-bar {
  height: 6px;
  border-radius: 999px;
  background: var(--surface-2);
  overflow: hidden;
}
.pf-fill {
  height: 100%;
  border-radius: 999px;
  background: var(--accent);
  width: 0%;
  transition: width .2s ease;
}
.tel-card.hidden { display: none; }
.sb-foot {
  padding: 12px 14px;
  border-top: 1px solid var(--border);
  flex-shrink: 0;
}
.airgap-pill {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 11px;
  border-radius: 9px;
  background: var(--surface);
  border: 1px solid var(--border);
  font-size: 12px;
  color: var(--muted);
}
.airgap-pill svg { width: 14px; height: 14px; color: var(--accent); flex-shrink: 0; }

/* Center Column */
.main {
  display: flex;
  flex-direction: column;
  min-width: 0;
  min-height: 0;
  background: var(--bg);
  position: relative;
}
.topbar {
  height: 56px;
  padding: 0 18px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-shrink: 0;
}
.tb-left, .tb-right {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}
.mob-menu-btn {
  display: none;
  width: 34px;
  height: 34px;
  border-radius: 8px;
  border: 1px solid var(--border-2);
  background: var(--surface);
  cursor: pointer;
  place-items: center;
}
.model-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  height: 32px;
  padding: 0 12px;
  border-radius: 8px;
  background: var(--surface);
  border: 1px solid var(--border-2);
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  max-width: 240px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.model-pill:hover { border-color: var(--accent); }
.stat-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 28px;
  padding: 0 10px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 650;
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--muted);
  white-space: nowrap;
}
.stat-pill.hit {
  background: var(--accent-soft);
  border-color: var(--accent-border);
  color: var(--accent-text);
}
.tb-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 30px;
  padding: 0 9px;
  border-radius: 8px;
  background: transparent;
  border: 1px solid transparent;
  color: var(--muted);
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
  transition: background .12s, color .12s, border-color .12s;
}
.tb-btn:hover { background: var(--surface-2); color: var(--text); }
.tb-btn.active {
  background: var(--accent-soft);
  border-color: var(--accent-border);
  color: var(--accent-text);
}
.tb-btn svg { width: 14px; height: 14px; flex-shrink: 0; }

/* Settings Drawer */
.settings-drawer {
  display: none;
  background: var(--sidebar);
  border-bottom: 1px solid var(--border);
  padding: 12px 18px;
  flex-shrink: 0;
}
.settings-drawer.open { display: block; }
.settings-grid {
  max-width: 780px;
  margin: 0 auto;
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 10px;
}
.field { display: flex; flex-direction: column; gap: 4px; }
.field.wide { grid-column: 1 / -1; }
.field label {
  font-size: 10.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
}
.field input, .field textarea {
  background: var(--surface);
  border: 1px solid var(--border-2);
  border-radius: 8px;
  padding: 6px 10px;
  font-size: 13px;
  width: 100%;
}
.field input:focus, .field textarea:focus { outline: none; border-color: var(--accent); }

/* Chat Stream */
#chatWrap {
  flex: 1;
  overflow-y: auto;
  padding: 24px 20px 18px;
}
#chat {
  max-width: 760px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 20px;
  min-height: 100%;
}
.welcome {
  margin: auto;
  text-align: center;
  max-width: 560px;
  padding: 20px 8px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
}
.welcome-icon {
  width: 44px;
  height: 44px;
  border-radius: 12px;
  background: var(--accent-soft);
  border: 1px solid var(--accent-border);
  color: var(--accent);
  display: grid;
  place-items: center;
}
.welcome-icon svg { width: 24px; height: 24px; }
.welcome h1 { font-size: 22px; font-weight: 750; letter-spacing: -0.02em; }
.welcome p { color: var(--muted); font-size: 13.5px; max-width: 440px; }
.chips { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin-top: 6px; }
.chip {
  background: var(--surface);
  border: 1px solid var(--border-2);
  border-radius: 10px;
  padding: 8px 13px;
  font-size: 12.5px;
  font-weight: 550;
  cursor: pointer;
  color: var(--text);
  transition: border-color .15s, background .15s;
}
.chip:hover { border-color: var(--accent); background: var(--accent-soft); }

/* Messages */
.msg-row { display: flex; gap: 12px; align-items: flex-start; }
.msg-row.user { justify-content: flex-end; }
.msg-avatar {
  width: 26px;
  height: 26px;
  margin-top: 2px;
  color: var(--accent);
  flex-shrink: 0;
  display: grid;
  place-items: center;
}
[data-theme="light"] .msg-avatar { color: var(--text); }
.msg-avatar svg { width: 20px; height: 20px; }
.msg-bubble.user {
  background: var(--user-bg);
  border: 1px solid var(--user-border);
  border-radius: 12px;
  padding: 11px 16px;
  max-width: min(82%, 580px);
  white-space: pre-wrap;
  word-break: break-word;
  font-size: 14px;
}
.msg-content {
  flex: 1;
  min-width: 0;
  word-break: break-word;
}
.msg-foot {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  margin-top: 10px;
  font-size: 12px;
  color: var(--muted);
}
.foot-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  background: none;
  border: none;
  color: var(--muted);
  font-size: 12px;
  font-weight: 550;
  cursor: pointer;
  padding: 3px 6px;
  border-radius: 6px;
}
.foot-btn:hover { background: var(--surface-2); color: var(--text); }
.foot-btn svg { width: 13px; height: 13px; }
.turn-tps { color: var(--muted); font-size: 12px; }

/* Thinking pill */
details.think {
  display: inline-block;
  max-width: 100%;
  margin: 0 0 12px 0;
}
details.think[open] { display: block; }
details.think summary {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  cursor: pointer;
  padding: 6px 12px;
  border-radius: 9px;
  background: var(--surface-2);
  border: 1px solid var(--border-2);
  font-size: 12.5px;
  font-weight: 600;
  color: var(--muted);
  list-style: none;
  user-select: none;
}
[data-theme="light"] details.think summary {
  background: var(--accent-soft);
  border-color: var(--accent-border);
  color: var(--accent-text);
}
details.think summary::-webkit-details-marker { display: none; }
details.think summary::after { content: '▾'; font-size: 11px; opacity: .75; }
details.think[open] summary::after { content: '▴'; }
.think-body {
  margin-top: 8px;
  padding: 10px 12px;
  border-radius: 9px;
  background: var(--surface);
  border: 1px solid var(--border);
  font-size: 12.5px;
  color: var(--muted);
  white-space: pre-wrap;
  max-height: 260px;
  overflow-y: auto;
}

/* Markdown & Citations */
.body p { margin: 0 0 10px; }
.body p:last-child { margin-bottom: 0; }
.body h1, .body h2, .body h3 { margin: 14px 0 8px; font-weight: 750; letter-spacing: -0.02em; }
.body h1 { font-size: 18px; }
.body h2 { font-size: 16px; }
.body h3 { font-size: 14.5px; color: var(--accent-text); }
.body ul, .body ol { margin: 6px 0 10px 20px; }
.body li { margin: 5px 0; }
.body blockquote {
  border-left: 3px solid var(--accent);
  padding: 4px 12px;
  margin: 8px 0;
  color: var(--muted);
  background: var(--accent-soft);
  border-radius: 0 6px 6px 0;
}
.body hr { border: none; border-top: 1px solid var(--border); margin: 12px 0; }
.body code {
  background: var(--surface-2);
  color: var(--accent-text);
  border: 1px solid var(--border);
  padding: 1px 5px;
  border-radius: 5px;
  font: 12.5px/1.4 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.cite-pill {
  display: inline-flex;
  align-items: center;
  padding: 1px 7px;
  margin: 0 2px;
  border-radius: 6px;
  font-size: 11.5px;
  font-weight: 650;
  background: var(--accent-soft);
  border: 1px solid var(--accent-border);
  color: var(--accent-text);
  cursor: pointer;
  vertical-align: 1px;
}
.cite-pill:hover { background: var(--accent); color: var(--btn-ink); }
.body table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 13px; display: block; overflow-x: auto; }
.trunc-banner {
  margin-top: 10px;
  padding: 8px 12px;
  border-radius: 9px;
  border: 1px solid var(--accent-border);
  background: var(--accent-soft);
  color: var(--text);
  font-size: 12.5px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}
.trunc-actions { display: flex; gap: 6px; flex-shrink: 0; }
.trunc-btn {
  background: var(--surface);
  border: 1px solid var(--border-2);
  color: var(--accent-text);
  border-radius: 7px;
  padding: 4px 10px;
  font-size: 12px;
  font-weight: 650;
  cursor: pointer;
}
.trunc-btn:hover { background: var(--accent); color: var(--btn-ink); border-color: var(--accent); }
.body th, .body td { border: 1px solid var(--border); padding: 6px 10px; text-align: left; }
.body th { background: var(--surface-2); color: var(--accent-text); }
.code-wrap { margin: 10px 0; border: 1px solid var(--border-2); border-radius: 10px; overflow: hidden; background: var(--code-bg); }
.code-hdr {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 6px 12px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  font-size: 11.5px;
  color: var(--muted);
}
.code-hdr button {
  background: transparent;
  border: 1px solid var(--border-2);
  color: var(--accent-text);
  border-radius: 6px;
  padding: 2px 9px;
  font-size: 11px;
  font-weight: 650;
  cursor: pointer;
}
.code-hdr button:hover { background: var(--accent-soft); border-color: var(--accent); }
.code-wrap pre {
  padding: 12px 14px;
  overflow-x: auto;
  margin: 0;
  font: 12.5px/1.55 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.code-wrap pre code { background: none; border: none; color: var(--text); padding: 0; }
.cursor {
  display: inline-block;
  width: 7px;
  height: 15px;
  background: var(--accent);
  vertical-align: -2px;
  margin-left: 2px;
  animation: blink 1s steps(2, end) infinite;
}
@keyframes blink { 50% { opacity: 0; } }

/* Composer */
.composer-wrap {
  padding: 10px 20px 18px;
  flex-shrink: 0;
}
.composer-box {
  max-width: 760px;
  margin: 0 auto;
  background: var(--surface);
  border: 1px solid var(--border-2);
  border-radius: 14px;
  padding: 10px 12px 10px 14px;
  box-shadow: var(--shadow);
  transition: border-color .15s;
}
.composer-box:focus-within { border-color: var(--accent); }
#input {
  width: 100%;
  background: transparent;
  border: none;
  resize: none;
  min-height: 36px;
  max-height: 160px;
  font-size: 14px;
  line-height: 1.45;
  padding: 2px 0 8px;
}
#input:focus { outline: none; }
#input::placeholder { color: var(--muted-2); }
.composer-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.comp-left { display: flex; align-items: center; gap: 6px; }
.comp-icon {
  width: 32px;
  height: 32px;
  border-radius: 8px;
  border: none;
  background: transparent;
  color: var(--muted);
  cursor: pointer;
  display: grid;
  place-items: center;
}
.comp-icon:hover { background: var(--surface-2); color: var(--text); }
.comp-icon svg { width: 16px; height: 16px; }
.comp-pill {
  height: 28px;
  padding: 0 11px;
  border-radius: 999px;
  border: 1px solid var(--border-2);
  background: transparent;
  color: var(--muted);
  font-size: 12px;
  font-weight: 650;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.comp-pill:hover { border-color: var(--accent); color: var(--text); }
.comp-pill.active {
  background: var(--accent-soft);
  border-color: var(--accent);
  color: var(--accent-text);
}
.send-btn {
  height: 34px;
  padding: 0 18px;
  border-radius: 9px;
  border: none;
  background: var(--accent);
  color: var(--btn-ink);
  font-weight: 700;
  font-size: 13px;
  cursor: pointer;
  min-width: 72px;
  transition: background .15s;
}
.send-btn:hover { background: var(--accent-hover); }
.send-btn.stop { background: var(--danger); color: #fff; }

/* Right Panel: Engine Telemetry */
.telemetry {
  background: var(--sidebar);
  border-left: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  min-height: 0;
  overflow-y: auto;
  padding: 16px 14px;
  gap: 12px;
}
.tel-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 2px 2px 4px;
}
.tel-title {
  font-size: 11px;
  font-weight: 750;
  letter-spacing: 0.08em;
  color: var(--muted);
  text-transform: uppercase;
}
.tel-status {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  font-weight: 750;
  color: var(--accent-text);
  letter-spacing: 0.04em;
}
.tel-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--accent);
}
.tel-dot.err { background: var(--danger); }
.tel-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 13px 14px;
  box-shadow: var(--shadow);
}
.tel-lbl {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.07em;
  color: var(--muted-2);
  text-transform: uppercase;
  margin-bottom: 6px;
}
.tel-big {
  font-size: 24px;
  font-weight: 750;
  letter-spacing: -0.02em;
  color: var(--accent-text);
  line-height: 1.15;
}
[data-theme="light"] .tel-big { color: var(--text); }
.tel-big span {
  font-size: 13px;
  font-weight: 500;
  color: var(--muted);
  margin-left: 4px;
}
.spark-wrap {
  margin: 10px 0 8px;
  height: 46px;
  width: 100%;
}
.spark-wrap svg { width: 100%; height: 100%; display: block; overflow: visible; }
.tel-sub { font-size: 12px; color: var(--muted); }
.mem-bar {
  height: 7px;
  border-radius: 999px;
  background: var(--surface-2);
  overflow: hidden;
  margin: 10px 0 8px;
}
.mem-fill {
  height: 100%;
  border-radius: 999px;
  background: var(--accent);
  width: 0%;
  transition: width .3s ease;
}
.hw-lines {
  display: flex;
  flex-direction: column;
  gap: 3px;
  font-size: 12.5px;
  color: var(--text);
  font-weight: 550;
}
.hw-lines span.muted { color: var(--muted); font-weight: 500; }

/* Sources */
.src-sec { display: flex; flex-direction: column; gap: 8px; margin-top: 2px; }
.src-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent);
  border-radius: 9px;
  padding: 9px 11px;
  cursor: pointer;
  transition: border-color .15s, background .15s;
}
.src-card:hover, .src-card.hl { background: var(--accent-soft); border-color: var(--accent); }
.src-name { font-size: 12px; font-weight: 700; color: var(--text); margin-bottom: 3px; }
.src-snip {
  font-size: 11.5px;
  color: var(--muted);
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
.src-card.expanded .src-snip { -webkit-line-clamp: unset; white-space: pre-wrap; }
.src-empty { font-size: 12px; color: var(--muted-2); padding: 4px 2px; }

/* Responsive drawer for <= 980px */
.scrim { display: none; position: fixed; inset: 0; background: rgba(0,0,0,.45); z-index: 25; }
.scrim.show { display: block; }
@media (max-width: 1040px) {
  .app { grid-template-columns: 230px minmax(0, 1fr) 0px; }
  .telemetry { position: fixed; top: 0; right: 0; bottom: 0; width: 280px; z-index: 35; transform: translateX(100%); transition: transform .2s; }
  .app.tel-open .telemetry { transform: translateX(0); opacity: 1; pointer-events: auto; }
}
@media (max-width: 760px) {
  .app, .app.tel-hidden { grid-template-columns: minmax(0, 1fr); }
  .sidebar { position: fixed; top: 0; left: 0; bottom: 0; width: 260px; transform: translateX(-100%); transition: transform .2s; }
  .app.sb-open .sidebar { transform: translateX(0); }
  .mob-menu-btn { display: grid; }
  .stat-pill { display: none; }
  .tb-btn span { display: none; }
  .topbar { padding: 0 12px; }
  #chatWrap { padding: 16px 12px; }
  .composer-wrap { padding: 8px 12px 12px; }
}
@media (prefers-reduced-motion: reduce) {
  .cursor { animation: none; }
}
</style>
</head>
<body>
<div class="app" id="app">
  <!-- LEFT SIDEBAR -->
  <aside class="sidebar" aria-label="Chats and documents">
    <div class="sb-head">
      <div class="brand">
        <span class="brand-logo" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="currentColor">
            <path d="M1 1h6v6H1zM17 1h6v6h-6zM9 9h6v6H9zM1 17h6v6H1zM9 17h6v6H9z"/>
            <path fill="none" stroke="currentColor" stroke-width="1.6" d="M9.8 1.8h4.4v4.4H9.8zM1.8 9.8h4.4v4.4H1.8zM17.8 9.8h4.4v4.4h-4.4zM17.8 17.8h4.4v4.4h-4.4z"/>
          </svg>
        </span>
        <span>lutcore</span>
      </div>
      <span class="ver-pill" id="verPill">v0.3</span>
    </div>

    <button type="button" class="new-chat-btn" id="newChatBtn">＋ New chat</button>

    <div class="sb-scroll">
      <div>
        <div class="sb-sec-title"><span data-i18n="chats">Chats</span></div>
        <div class="chat-list" id="chatList"></div>
      </div>

      <div>
        <div class="sb-sec-title">
          <span data-i18n="docsTitle">Documents · BM25</span>
          <span id="docCount">0</span>
        </div>
        <div class="doc-list" id="docList"></div>
        <input type="file" id="docInput" hidden multiple accept=".pdf,.docx,.txt,.md,.csv,.json,.xml,.yaml,.yml,.log,.py,.js,.ts,.c,.cpp,.h,.hpp,.html,.css,.sh,.sql">
        <button type="button" class="add-docs-btn" id="addDocsBtn">＋ Add documents</button>
        <div class="doc-status" id="docStatus">PDF, DOCX, TXT, MD, code</div>
      </div>
    </div>

    <div class="sb-foot">
      <div class="airgap-pill">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M12 2l7 4v6c0 5-3.5 8.5-7 10-3.5-1.5-7-5-7-10V6l7-4z"/>
        </svg>
        <span data-i18n="airgap">Air-gapped · 0% GPU</span>
      </div>
    </div>
  </aside>

  <!-- CENTER CHAT -->
  <section class="main">
    <header class="topbar">
      <div class="tb-left">
        <button type="button" class="mob-menu-btn" id="mobMenuBtn" aria-label="Toggle sidebar">☰</button>
        <button type="button" class="model-pill" id="modelPill" title="Engine settings">
          <span id="modelName">connecting…</span>
          <span style="opacity:.6">▾</span>
        </button>
        <span class="stat-pill" id="kvPill">KV HIT · 0 tok</span>
        <span class="stat-pill" id="ctxPill">ctx 0 / 0</span>
      </div>
      <div class="tb-right">
        <button type="button" class="tb-btn" id="thinkBtn" title="Toggle thinking mode">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 18h6M10 22h4M12 2a7 7 0 0 0-4 12.7V17h8v-2.3A7 7 0 0 0 12 2z"/></svg>
          <span data-i18n="think">Think</span>
        </button>
        <button type="button" class="tb-btn" id="voiceBtn" title="Auto-read replies (local TTS)">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M11 5L6 9H2v6h4l5 4V5zM15.5 8.5a5 5 0 0 1 0 7M19 5a9.5 9.5 0 0 1 0 14"/></svg>
          <span data-i18n="voice">Voice</span>
        </button>
        <button type="button" class="tb-btn" id="langBtn" title="Switch language (PL / EN)"><span id="langLabel">PL</span></button>
        <button type="button" class="tb-btn" id="themeBtn" title="Switch Dark / Light theme">
          <span id="themeIcon">☀</span>
        </button>
        <button type="button" class="tb-btn active" id="telBtn" title="Toggle Engine Telemetry">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 20v-6M10 20V10M16 20v-8M22 20V4"/></svg>
          <span data-i18n="telemetry">Telemetry</span>
        </button>
      </div>
    </header>

    <div class="settings-drawer" id="settingsDrawer" aria-label="Generation settings">
      <div class="settings-grid">
        <div class="field">
          <label for="maxTok" data-i18n="maxTokens">Max tokens</label>
          <input id="maxTok" type="number" value="2048" min="16" max="32768">
        </div>
        <div class="field">
          <label for="temp" data-i18n="temperature">Temperature</label>
          <input id="temp" type="number" value="0.60" min="0.00" max="2.00" step="0.05">
        </div>
        <div class="field">
          <label for="rp" data-i18n="repeatPenalty">Repeat penalty</label>
          <input id="rp" type="number" value="1.08" min="1.00" max="2.00" step="0.01">
        </div>
        <div class="field">
          <label for="apiKey" data-i18n="apiKey">API key (optional)</label>
          <input id="apiKey" type="password" placeholder="Bearer token if --api-key">
        </div>
        <div class="field wide">
          <label for="sysPrompt" data-i18n="sysPrompt">System prompt (optional)</label>
          <textarea id="sysPrompt" rows="2" placeholder="e.g. Answer concisely and cite document sources as [1], [2]."></textarea>
        </div>
      </div>
    </div>

    <div id="chatWrap">
      <main id="chat"></main>
    </div>

    <div class="composer-wrap">
      <div class="composer-box">
        <textarea id="input" rows="1" placeholder="Ask lutcore..."></textarea>
        <div class="composer-bar">
          <div class="comp-left">
            <button type="button" class="comp-icon" id="attachBtn" title="Add text/code documents for BM25 RAG" aria-label="Attach document">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21.4 11.1l-9.2 9.2a6 6 0 0 1-8.5-8.5l9.2-9.2a4 4 0 0 1 5.6 5.6l-9.2 9.2a2 2 0 0 1-2.8-2.8l8.5-8.5"/></svg>
            </button>
            <button type="button" class="comp-pill" id="ragBtn" title="Search loaded BM25 documents and cite sources">RAG</button>
            <button type="button" class="comp-pill" id="exportBtn" title="Export current chat to Markdown">Export</button>
          </div>
          <button type="button" class="send-btn" id="sendBtn">Send</button>
        </div>
      </div>
    </div>
  </section>

  <!-- RIGHT PANEL: ENGINE TELEMETRY -->
  <aside class="telemetry" id="telemetryPanel" aria-label="Engine telemetry">
    <div class="tel-head">
      <span class="tel-title" data-i18n="engineTel">Engine Telemetry</span>
      <span class="tel-status"><span class="tel-dot" id="telDot"></span><span id="telState">READY</span></span>
    </div>

    <div class="tel-card hidden" id="prefillCard">
      <div class="tel-lbl" id="telPfTitle">Reading Context</div>
      <div class="tel-big"><span id="telPfEta" style="font-size:22px;font-weight:750;color:inherit;margin:0">—</span><span data-i18n="left">left</span></div>
      <div class="mem-bar"><div class="mem-fill" id="telPfFill"></div></div>
      <div class="tel-sub" id="telPfSub">0 / 0 tok</div>
    </div>

    <div class="tel-card">
      <div class="tel-lbl" data-i18n="decodeSpeed">Decode Speed</div>
      <div class="tel-big"><span id="telDecode" style="font-size:24px;font-weight:750;color:inherit;margin:0">—</span><span>tok/s</span></div>
      <div class="spark-wrap">
        <svg id="sparkSvg" viewBox="0 0 220 46" preserveAspectRatio="none">
          <defs>
            <linearGradient id="sparkGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="var(--accent)" stop-opacity="0.38"/>
              <stop offset="100%" stop-color="var(--accent)" stop-opacity="0.0"/>
            </linearGradient>
          </defs>
          <path id="sparkArea" fill="url(#sparkGrad)" d=""/>
          <path id="sparkLine" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" d=""/>
        </svg>
      </div>
      <div class="tel-sub" id="telPrefill">Prefill: — tok/s</div>
    </div>

    <div class="tel-card">
      <div class="tel-lbl" data-i18n="memory">Memory</div>
      <div class="tel-big"><span id="telMemUsed" style="font-size:24px;font-weight:750;color:inherit;margin:0">—</span><span id="telMemTot">/ — GiB</span></div>
      <div class="mem-bar"><div class="mem-fill" id="memFill"></div></div>
      <div class="tel-sub" id="telSwap">Swap: 0 MiB</div>
    </div>

    <div class="tel-card">
      <div class="tel-lbl" data-i18n="hardware">Hardware</div>
      <div class="hw-lines">
        <span id="hwIsa">AVX2 · —T</span>
        <span id="hwTemp" class="muted">—°C</span>
        <span class="muted">GPU: 0%</span>
      </div>
    </div>

    <div class="src-sec">
      <div class="tel-lbl" style="margin:4px 2px 0" data-i18n="sources">Sources</div>
      <div id="sourcesList"><div class="src-empty">Add documents &amp; enable RAG to see cited passages here.</div></div>
    </div>
  </aside>
</div>
<div class="scrim" id="scrim"></div>

<script>
const $ = id => document.getElementById(id);
const appEl = $('app');
const chatWrap = $('chatWrap');
const chatEl = $('chat');
const inputEl = $('input');
const sendBtn = $('sendBtn');
const chatListEl = $('chatList');
const docListEl = $('docList');
const docCountEl = $('docCount');
const docInput = $('docInput');
const sourcesListEl = $('sourcesList');
const settingsDrawer = $('settingsDrawer');
const maxTokEl = $('maxTok');
const tempEl = $('temp');
const rpEl = $('rp');
const apiKeyEl = $('apiKey');
const sysPromptEl = $('sysPrompt');

const LOGO_SVG = `<svg viewBox="0 0 24 24" fill="currentColor"><path d="M1 1h6v6H1zM17 1h6v6h-6zM9 9h6v6H9zM1 17h6v6H1zM9 17h6v6H9z"/><path fill="none" stroke="currentColor" stroke-width="1.6" d="M9.8 1.8h4.4v4.4H9.8zM1.8 9.8h4.4v4.4H1.8zM17.8 9.8h4.4v4.4h-4.4zM17.8 17.8h4.4v4.4h-4.4z"/></svg>`;
const COPY_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>`;
const LISTEN_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M11 5L6 9H2v6h4l5 4V5zM15.5 8.5a5 5 0 0 1 0 7"/></svg>`;
const REGEN_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>`;

const I18N = {
  en: {
    newChat: '＋ New chat',
    chats: 'Chats',
    docsTitle: 'Documents · BM25',
    docsTitleHybrid: 'Documents · Hybrid',
    ragBm25: 'RAG: BM25',
    ragHybrid: 'RAG: Hybrid',
    indexingVec: 'Indexing vectors',
    addDocs: '＋ Add documents',
    docHint: 'PDF, DOCX, TXT, MD, code',
    airgap: 'Air-gapped · 0% GPU',
    think: 'Think',
    voice: 'Voice',
    telemetry: 'Telemetry',
    maxTokens: 'Max tokens',
    temperature: 'Temperature',
    repeatPenalty: 'Repeat penalty',
    apiKey: 'API key (optional)',
    apiKeyPh: 'Bearer token if --api-key',
    sysPrompt: 'System prompt (optional)',
    sysPromptPh: 'e.g. Answer concisely and cite document sources as [1], [2].',
    askPh: 'Ask lutcore...',
    send: 'Send',
    stop: 'Stop',
    exportBtn: 'Export',
    engineTel: 'Engine Telemetry',
    left: 'left',
    decodeSpeed: 'Decode Speed',
    memory: 'Memory',
    hardware: 'Hardware',
    sources: 'Sources',
    sourcesEmpty: 'Add documents & enable RAG to see cited passages here.',
    ready: 'READY',
    prefill: 'PREFILL',
    generating: 'GENERATING',
    readingPdf: 'READING PDF',
    authReq: 'AUTH REQ',
    offline: 'OFFLINE',
    serverOffline: 'server offline',
    newChatTitle: 'New chat',
    deleteChat: 'Delete chat',
    welcomeDesc: 'Running <strong>{model}</strong> 100% offline on CPU. Drop documents in the sidebar for instant BM25 RAG.',
    starters: [
      ['Summarize loaded documents', 'Summarize the key points from the attached documents and cite sources as [1], [2].'],
      ['Explain AVX2 Vec-LUT', 'Explain how AVX2 vpshufb lookup tables speed up ternary LLM inference on CPU.'],
      ['Translate PL ↔ EN', 'Translate the following text into natural English:\n\n'],
      ['Extract risks & deadlines', 'List all deadlines, obligations, and penalty clauses from the documents with citations.']
    ],
    readingDoc: 'Reading Document',
    readingCtx: 'Reading Context',
    readingDocDots: 'Reading document context…',
    readingPromptDots: 'Reading prompt…',
    stopped: 'Stopped.',
    copy: 'Copy',
    copied: 'Copied!',
    listen: 'Listen',
    regenerate: 'Regenerate',
    thinking: 'Thinking…',
    thought: 'Thought',
    quotaWarn: 'Browser storage full — older chats trimmed',
    noTextFound: 'No matching passages found in loaded documents',
    truncWarn: 'Stopped at Max tokens limit. Raise Max tokens in Settings or continue.',
    continueBtn: 'Continue',
    openSettings: 'Settings',
    continuePrompt: 'Continue exactly where you left off without repeating previous lines.'
  },
  pl: {
    newChat: '＋ Nowy czat',
    chats: 'Czaty',
    docsTitle: 'Dokumenty · BM25',
    docsTitleHybrid: 'Dokumenty · Hybrydowy',
    ragBm25: 'RAG: BM25',
    ragHybrid: 'RAG: Hybrydowy',
    indexingVec: 'Indeksowanie wektorów',
    addDocs: '＋ Dodaj dokumenty',
    docHint: 'PDF, DOCX, TXT, MD, kod',
    airgap: 'Offline · 0% GPU',
    think: 'Myśl',
    voice: 'Głos',
    telemetry: 'Telemetria',
    maxTokens: 'Max tokenów',
    temperature: 'Temperatura',
    repeatPenalty: 'Kara za powtórzenia',
    apiKey: 'Klucz API (opcjonalny)',
    apiKeyPh: 'Token Bearer, jeśli użyto --api-key',
    sysPrompt: 'Prompt systemowy (opcjonalny)',
    sysPromptPh: 'np. Odpowiadaj zwięźle i cytuj źródła dokumentów jako [1], [2].',
    askPh: 'Zapytaj lutcore...',
    send: 'Wyślij',
    stop: 'Stop',
    exportBtn: 'Eksportuj',
    engineTel: 'Telemetria silnika',
    left: 'pozostało',
    decodeSpeed: 'Szybkość dekodowania',
    memory: 'Pamięć',
    hardware: 'Sprzęt',
    sources: 'Źródła',
    sourcesEmpty: 'Dodaj dokumenty i włącz RAG, aby zobaczyć cytowane fragmenty.',
    ready: 'GOTOWY',
    prefill: 'PREFILL',
    generating: 'GENEROWANIE',
    readingPdf: 'ODCZYT PDF',
    authReq: 'WYMAGA KLUCZA',
    offline: 'OFFLINE',
    serverOffline: 'serwer offline',
    newChatTitle: 'Nowy czat',
    deleteChat: 'Usuń czat',
    welcomeDesc: 'Model <strong>{model}</strong> działa w 100% offline na CPU. Dodaj dokumenty w panelu bocznym, aby używać lokalnego RAG BM25.',
    starters: [
      ['Podsumuj dokumenty', 'Podsumuj najważniejsze informacje z załączonych dokumentów i zacytuj źródła jako [1], [2].'],
      ['Wyjaśnij AVX2 Vec-LUT', 'Wyjaśnij, jak tablice przeglądowe AVX2 vpshufb przyspieszają wnioskowanie LLM na CPU.'],
      ['Przetłumacz PL ↔ EN', 'Przetłumacz poniższy tekst na naturalny język angielski:\n\n'],
      ['Wypisz ryzyka i terminy', 'Wypisz wszystkie terminy, zobowiązania i kary z dokumentów wraz z cytatami.']
    ],
    readingDoc: 'Odczyt dokumentu',
    readingCtx: 'Odczyt kontekstu',
    readingDocDots: 'Wczytywanie kontekstu dokumentu…',
    readingPromptDots: 'Wczytywanie promptu…',
    stopped: 'Zatrzymano.',
    copy: 'Kopiuj',
    copied: 'Skopiowano!',
    listen: 'Odsłuchaj',
    regenerate: 'Ponów',
    thinking: 'Myślenie…',
    thought: 'Analiza',
    quotaWarn: 'Pamięć przeglądarki pełna — usunięto najstarsze czaty',
    noTextFound: 'Brak pasujących fragmentów w załadowanych dokumentach',
    truncWarn: 'Zatrzymano na limicie Max tokenów. Zwiększ limit w Ustawieniach lub kontynuuj.',
    continueBtn: 'Kontynuuj',
    openSettings: 'Ustawienia',
    continuePrompt: 'Kontynuuj dokładnie od miejsca przerwania, bez powtarzania poprzednich linii.'
  }
};

let lang = (navigator.language || '').toLowerCase().startsWith('pl') ? 'pl' : 'en';
function t(key) { return (I18N[lang] && I18N[lang][key]) || I18N.en[key] || key; }

const STOPWORDS = new Set([
  'the','and','for','that','with','this','from','are','was','were','have','has','had','not','but','you','your','can','all','any','what','which','who','how','when','where','why','into','onto','about','there','their','they','them','will','would','should','could','been','being','its','our','out','was','also','then','than',
  'i','w','z','na','do','od','po','za','ze','we','to','co','jak','oraz','jest','sa','sie','nie','tak','dla','przez','przy','pod','nad','bez','juz','tylko','tez','jego','jej','ich','ten','ta','te','tym','tego','tej','ktory','ktora','ktore','ktorych','bardzo','moze','byc','jako','czy','ale','lub','albo','aby','żeby','dla','o'
]);

let modelId = 'lutcore';
let ctxMax = 0;
let isMaple = false;
let embedReady = false;
let embedModel = '';
let embedDim = 0;
let thinkEnabled = false;
let voiceEnabled = false;
let ragEnabled = false;
let controller = null;
let speedHistory = [];
let lastSources = [];
let curTelStateKey = 'ready';
let curTelErr = false;

let chats = [];
let activeChatId = null;
let docs = [];

function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function authHeaders(extra = {}) {
  const h = Object.assign({}, extra);
  const key = apiKeyEl.value.trim();
  if (key) h['Authorization'] = 'Bearer ' + key;
  return h;
}

function updateRagModeUI() {
  const rb = $('ragBtn');
  if (rb) {
    rb.textContent = embedReady ? t('ragHybrid') : t('ragBm25');
    rb.title = embedReady
      ? `BM25 + ${embedModel} (${embedDim}d) · RRF`
      : 'Search loaded BM25 documents and cite sources';
  }
  const dt = document.querySelector('[data-i18n="docsTitle"]');
  if (dt) dt.textContent = embedReady ? t('docsTitleHybrid') : t('docsTitle');
}

function applyLangUI() {
  document.documentElement.lang = lang;
  document.querySelectorAll('[data-i18n]').forEach(el => {
    el.textContent = t(el.dataset.i18n);
  });
  updateRagModeUI();
  $('newChatBtn').textContent = t('newChat');
  $('addDocsBtn').textContent = t('addDocs');
  $('exportBtn').textContent = t('exportBtn');
  $('input').placeholder = t('askPh');
  sendBtn.textContent = controller ? t('stop') : t('send');
  apiKeyEl.placeholder = t('apiKeyPh');
  sysPromptEl.placeholder = t('sysPromptPh');
  $('langLabel').textContent = lang === 'pl' ? 'EN' : 'PL';
  if (!docs.length && !$('docStatus').classList.contains('err')) setDocStatus(t('docHint'), false);
  setTelStateKey(curTelStateKey, curTelErr);
  renderChatList();
  renderSources();
  renderActiveChat();
}

let maxTokCustom = false;

function loadPrefs() {
  try {
    const p = JSON.parse(localStorage.getItem('lutcore_ui_v2') || '{}');
    const theme = p.theme === 'light' ? 'light' : 'dark';
    applyTheme(theme, false);
    if (p.lang === 'pl' || p.lang === 'en') lang = p.lang;
    maxTokCustom = !!p.maxTokCustom;
    if (p.maxTok) maxTokEl.value = p.maxTok;
    if (p.temp !== undefined) tempEl.value = p.temp;
    if (p.rp) {
      rpEl.value = (!p.rpVer && Number(p.rp) === 1) ? '1.12' : p.rp;
    }
    if ((!p.prefsVer || p.prefsVer < 2) && Number(tempEl.value) === 0 && Number(rpEl.value) === 1.12) {
      tempEl.value = '0.60';
      rpEl.value = '1.08';
    }
    if (typeof p.sysPrompt === 'string') sysPromptEl.value = p.sysPrompt;
    if (Array.isArray(p.chats) && p.chats.length) {
      chats = p.chats;
      activeChatId = p.activeChatId || chats[0].id;
    }
  } catch {}
  if (!chats.length) createChat(false);
}

function savePrefs() {
  const base = {
    theme: document.documentElement.dataset.theme,
    lang,
    maxTok: maxTokEl.value,
    maxTokCustom,
    temp: tempEl.value,
    rp: rpEl.value,
    rpVer: 1,
    prefsVer: 2,
    sysPrompt: sysPromptEl.value,
    activeChatId
  };
  for (const limit of [25, 8, 2]) {
    try {
      localStorage.setItem('lutcore_ui_v2', JSON.stringify(Object.assign({}, base, { chats: chats.slice(0, limit) })));
      if (limit < 25) setDocStatus(t('quotaWarn'), true);
      return;
    } catch (err) {
      if (limit === 2) setDocStatus(t('quotaWarn'), true);
    }
  }
}

function applyTheme(theme, persist = true) {
  document.documentElement.dataset.theme = theme;
  $('themeIcon').textContent = theme === 'dark' ? '☀' : '☾';
  if (persist) savePrefs();
}

function activeChat() {
  return chats.find(c => c.id === activeChatId) || chats[0];
}

function createChat(render = true) {
  if (controller) controller.abort();
  const c = { id: 'c_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6), title: t('newChatTitle'), messages: [], sources: [] };
  chats.unshift(c);
  activeChatId = c.id;
  lastSources = [];
  if (render) {
    savePrefs();
    renderChatList();
    renderActiveChat();
    renderSources();
    inputEl.focus();
  }
}

function renderChatList() {
  chatListEl.innerHTML = chats.map(c => `
    <div class="chat-item${c.id === activeChatId ? ' active' : ''}" data-cid="${esc(c.id)}">
      <span class="ci-title">${esc(c.title)}</span>
      <button type="button" class="ci-del" data-del-cid="${esc(c.id)}" title="${esc(t('deleteChat'))}" aria-label="${esc(t('deleteChat'))}">×</button>
    </div>`).join('');
}

// --- Lightweight Client-Side BM25 + Hybrid Vector Cache (zero dependencies, PL + EN) ---
const CHUNK_SOFT = 620;
const CHUNK_HARD = 750;
const CHUNK_MIN = 140;
const CHUNK_OVERLAP = 90;
const CHUNK_PARAMS_TAG = `c${CHUNK_SOFT}_h${CHUNK_HARD}_o${CHUNK_OVERLAP}`;

function tokenize(text) {
  return (text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || []);
}

function chunkDocument(name, text, isPaged = false) {
  const clean = text.replace(/\u200b/g, '').replace(/\r\n/g, '\n');
  const chunks = [];
  if (isPaged) {
    const pages = clean.split('\f');
    for (let p = 0; p < pages.length; p++) {
      const pageTxt = pages[p].trim();
      if (!pageTxt) continue;
      const pageLabel = 'p.' + (p + 1);
      const paras = pageTxt.split(/\n{2,}/).map(s => s.trim()).filter(Boolean);
      let buf = '';
      const flushP = () => {
        if (!buf.trim()) return;
        const t = buf.trim();
        chunks.push({ docName: name, loc: pageLabel, text: t, tokens: tokenize(t) });
        buf = '';
      };
      for (const para of paras) {
        if ((buf.length + para.length) > CHUNK_SOFT && buf.length > CHUNK_MIN) flushP();
        buf += (buf ? '\n\n' : '') + para;
        while (buf.length > CHUNK_HARD) {
          const cut = buf.lastIndexOf(' ', CHUNK_SOFT);
          const idx = cut > 220 ? cut : CHUNK_SOFT;
          const part = buf.slice(0, idx).trim();
          chunks.push({ docName: name, loc: pageLabel, text: part, tokens: tokenize(part) });
          buf = buf.slice(Math.max(0, idx - CHUNK_OVERLAP)).trim();
        }
      }
      flushP();
    }
    return chunks;
  }
  const paras = clean.split(/\n{2,}/).map(s => s.trim()).filter(Boolean);
  let buf = '';
  let sec = 1;
  const flush = () => {
    if (!buf.trim()) return;
    const t = buf.trim();
    chunks.push({ docName: name, loc: 'sec ' + (sec++), text: t, tokens: tokenize(t) });
    buf = '';
  };
  for (const p of paras) {
    if ((buf.length + p.length) > CHUNK_SOFT && buf.length > CHUNK_MIN) flush();
    buf += (buf ? '\n\n' : '') + p;
    while (buf.length > CHUNK_HARD) {
      const cut = buf.lastIndexOf(' ', CHUNK_SOFT);
      const idx = cut > 220 ? cut : CHUNK_SOFT;
      const part = buf.slice(0, idx).trim();
      chunks.push({ docName: name, loc: 'sec ' + (sec++), text: part, tokens: tokenize(part) });
      buf = buf.slice(Math.max(0, idx - CHUNK_OVERLAP)).trim();
    }
  }
  flush();
  return chunks;
}

// --- IndexedDB Vector Cache (key = contentHash + embedModel + embedDim + chunkParams) ---
let vecDbPromise = null;
function openVecDb() {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  if (vecDbPromise) return vecDbPromise;
  vecDbPromise = new Promise(resolve => {
    try {
      const req = indexedDB.open('lutcore_rag_vec_cache_v1', 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains('vectors')) db.createObjectStore('vectors');
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch { resolve(null); }
  });
  return vecDbPromise;
}

async function hashTextHex(text) {
  if (typeof crypto !== 'undefined' && crypto.subtle && typeof TextEncoder !== 'undefined') {
    try {
      const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
      return Array.from(new Uint8Array(digest)).map(b => b.toString(16).padStart(2, '0')).join('');
    } catch {}
  }
  let h1 = 0x811c9dc5, h2 = 0x9e3779b9;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193);
    h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b);
  }
  return (h1 >>> 0).toString(16).padStart(8, '0') + (h2 >>> 0).toString(16).padStart(8, '0') + '_' + text.length;
}

async function idbGetVectors(key) {
  const db = await openVecDb();
  if (!db) return null;
  return new Promise(resolve => {
    try {
      const tx = db.transaction('vectors', 'readonly');
      const req = tx.objectStore('vectors').get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => resolve(null);
    } catch { resolve(null); }
  });
}

async function idbPutVectors(key, record) {
  const db = await openVecDb();
  if (!db) return;
  return new Promise(resolve => {
    try {
      const tx = db.transaction('vectors', 'readwrite');
      tx.objectStore('vectors').put(record, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch { resolve(); }
  });
}

function isOverviewQuery(query) {
  return /(podsumuj|streszcz|co\s+(dok[lł]adnie\s+)?zawiera|o\s+czym\s+(jest|m[oó]wi)|ca[lł](y|ego|ości)\s+dokument|og[oó]ln|przegl[aą]d|overview|summar(y|ize|ise)|what\s+does.*contain|what\s+is.*about|(entire|whole)\s+document)/i.test(query);
}

function selectSpreadChunks(all, topK = 3) {
  if (all.length <= topK) return all.map(chunk => ({ chunk, score: 1 }));
  const picked = [];
  const used = new Set();
  for (let i = 0; i < topK; i++) {
    const idx = Math.round((i * (all.length - 1)) / (topK - 1));
    if (!used.has(idx)) {
      used.add(idx);
      picked.push({ chunk: all[idx], score: 1 });
    }
  }
  return picked;
}

function searchBM25(query, topK = 3) {
  const all = [];
  for (const d of docs) for (const ch of d.chunks) all.push(ch);
  if (!all.length) return [];
  const overview = isOverviewQuery(query);
  const rawTerms = tokenize(query);
  const filtered = rawTerms.filter(w => !STOPWORDS.has(w));
  const qTerms = [...new Set(filtered)];
  if (!qTerms.length) return overview ? selectSpreadChunks(all, topK) : [];

  const N = all.length;
  let totalLen = 0;
  for (const ch of all) totalLen += ch.tokens.length;
  const avgdl = Math.max(totalLen / N, 1);
  const k1 = 1.5, b = 0.75;

  const df = new Map();
  for (const t of qTerms) df.set(t, 0);
  for (const ch of all) {
    const seen = new Set(ch.tokens);
    for (const t of qTerms) if (seen.has(t)) df.set(t, df.get(t) + 1);
  }

  const scored = [];
  for (const ch of all) {
    const tf = new Map();
    for (const tok of ch.tokens) if (df.has(tok)) tf.set(tok, (tf.get(tok) || 0) + 1);
    let score = 0;
    const dl = ch.tokens.length || 1;
    for (const t of qTerms) {
      const f = tf.get(t) || 0;
      if (!f) continue;
      const nq = df.get(t);
      const idf = Math.log(1 + (N - nq + 0.5) / (nq + 0.5));
      score += idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + b * (dl / avgdl))));
    }
    if (score > 0) scored.push({ chunk: ch, score });
  }
  scored.sort((a, b) => b.score - a.score);
  if (scored.length >= topK) return scored.slice(0, topK);
  if (overview) {
    const picked = scored.slice();
    const seen = new Set(picked.map(x => x.chunk));
    for (const sp of selectSpreadChunks(all, Math.max(topK, all.length < topK ? all.length : topK + scored.length))) {
      if (picked.length >= topK) break;
      if (!seen.has(sp.chunk)) {
        seen.add(sp.chunk);
        picked.push(sp);
      }
    }
    return picked.slice(0, topK);
  }
  return scored;
}

async function fetchEmbeddings(inputs, mode = 'document') {
  const res = await fetch('/v1/embeddings', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ input: inputs, mode })
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try { const j = await res.json(); if (j.error?.message) msg = j.error.message; } catch {}
    throw new Error(msg);
  }
  const data = await res.json();
  if (!data || !Array.isArray(data.data)) throw new Error('Invalid embeddings response');
  return data.data
    .slice()
    .sort((a, b) => (a.index || 0) - (b.index || 0))
    .map(item => new Float32Array(item.embedding || []));
}

function dotFloat32(a, b) {
  const n = Math.min(a.length, b.length);
  let s = 0;
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

// Hybrid RAG: combines BM25 lexical ranking + dense cosine vector ranking via RRF (k=60).
// Falls back cleanly to BM25 while background vector indexing is still running.
async function searchHybrid(query, topK = 3) {
  const all = [];
  for (const d of docs) for (const ch of d.chunks) all.push(ch);
  if (!all.length) return [];

  const vecChunks = embedReady ? all.filter(ch => ch.vec instanceof Float32Array && ch.vec.length > 0) : [];
  if (!vecChunks.length) return searchBM25(query, topK);

  // Full BM25 ranking (without overview fallback so lexical ranks are exact)
  const bm25Hits = searchBM25(query, all.length);
  const bm25Rank = new Map();
  bm25Hits.forEach((h, i) => bm25Rank.set(h.chunk, i + 1));

  let qVec = null;
  try {
    const vecs = await fetchEmbeddings([query], 'query');
    if (vecs.length && vecs[0].length > 0) qVec = vecs[0];
  } catch {
    return searchBM25(query, topK);
  }
  if (!qVec) return searchBM25(query, topK);

  const vecScored = vecChunks.map(ch => ({ chunk: ch, sim: dotFloat32(qVec, ch.vec) }));
  vecScored.sort((a, b) => b.sim - a.sim);
  const vecRank = new Map();
  vecScored.forEach((v, i) => vecRank.set(v.chunk, i + 1));

  const RRF_K = 60;
  const fused = all.map(ch => {
    let score = 0;
    const rb = bm25Rank.get(ch);
    const rv = vecRank.get(ch);
    if (rb !== undefined) score += 1 / (RRF_K + rb);
    if (rv !== undefined) score += 1 / (RRF_K + rv);
    return { chunk: ch, score };
  }).filter(x => x.score > 0);
  fused.sort((a, b) => b.score - a.score);
  return fused.slice(0, topK);
}

function renderDocs() {
  docCountEl.textContent = String(docs.length);
  if (!docs.length) {
    docListEl.innerHTML = '';
    return;
  }
  docListEl.innerHTML = docs.map(d => {
    const pages = d.pages || Math.max(1, Math.round(d.size / 2200));
    return `<div class="doc-item" title="${esc(d.name)} (${pages}p, ${d.chunks.length} chunks)">
      <span class="doc-dot"></span>
      <span class="di-name">${esc(d.name)}</span>
      <span class="doc-meta">${pages}p</span>
      <button type="button" class="di-del" data-del-doc="${esc(d.id)}" aria-label="Remove document">×</button>
    </div>`;
  }).join('');
}

function renderSources() {
  if (!lastSources.length) {
    sourcesListEl.innerHTML = `<div class="src-empty">${esc(t('sourcesEmpty'))}</div>`;
    return;
  }
  sourcesListEl.innerHTML = lastSources.map((s, i) => `
    <div class="src-card" data-src-idx="${i + 1}">
      <div class="src-name">[${i + 1}] ${esc(s.docName)} · ${esc(s.loc)}</div>
      <div class="src-snip">${esc(s.text)}</div>
    </div>`).join('');
}

function setDocStatus(msg, isErr = false, retryDocId = '') {
  const el = $('docStatus');
  el.classList.toggle('err', isErr);
  if (retryDocId) {
    el.innerHTML = `${esc(msg)} <button type="button" class="di-retry" data-retry-doc="${esc(retryDocId)}" style="margin-left:6px;padding:1px 7px;border:1px solid currentColor;border-radius:4px;background:transparent;color:inherit;cursor:pointer;font-size:11px;">${lang === 'pl' ? 'Ponów' : 'Retry'}</button>`;
    const rb = el.querySelector('[data-retry-doc]');
    if (rb) rb.onclick = () => retryDocIndexing(retryDocId);
  } else {
    el.textContent = msg;
  }
}

function retryDocIndexing(docId) {
  const doc = docs.find(d => d.id === docId);
  if (!doc || !embedReady) return;
  doc.vecError = '';
  if (!bgIndexQueue.some(j => j.doc.id === doc.id)) {
    bgIndexQueue.push({ doc, cacheKey: doc.cacheKey || '' });
  }
  setDocStatus(`${t('indexingVec')} ${doc.name}… (BM25 ready)`);
  processBgIndexQueue();
}

// Hardened client-side DOCX extractor (ZIP bounds checks + concurrent DecompressionStream + zip-bomb cap)
async function extractDocxText(buf) {
  const MAX_DOCX_XML_BYTES = 32 * 1024 * 1024;
  const u8 = new Uint8Array(buf);
  if (u8.length < 22) throw new Error('Invalid DOCX archive');
  const dv = new DataView(buf);
  let eocd = -1;
  for (let i = u8.length - 22; i >= Math.max(0, u8.length - 65557); i--) {
    if (dv.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
  }
  if (eocd < 0) throw new Error('Invalid DOCX archive');
  const cdSize = dv.getUint32(eocd + 12, true);
  const cdOff = dv.getUint32(eocd + 16, true);
  const cdCnt = dv.getUint16(eocd + 10, true);
  if (cdOff >= u8.length || cdSize > u8.length - cdOff) throw new Error('Corrupted DOCX central directory');
  const dec = new TextDecoder();
  let off = cdOff;
  for (let i = 0; i < cdCnt; i++) {
    if (off + 46 > u8.length || dv.getUint32(off, true) !== 0x02014b50) break;
    const method = dv.getUint16(off + 10, true);
    const compSize = dv.getUint32(off + 20, true);
    const uncompSize = dv.getUint32(off + 24, true);
    const nameLen = dv.getUint16(off + 28, true);
    const extraLen = dv.getUint16(off + 30, true);
    const commLen = dv.getUint16(off + 32, true);
    const localOff = dv.getUint32(off + 42, true);
    if (off + 46 + nameLen + extraLen + commLen > u8.length) throw new Error('Corrupted DOCX entry');
    const fname = dec.decode(u8.subarray(off + 46, off + 46 + nameLen));
    off += 46 + nameLen + extraLen + commLen;
    if (fname !== 'word/document.xml') continue;
    if (uncompSize > MAX_DOCX_XML_BYTES) throw new Error('DOCX XML exceeds 32 MiB limit');
    if (localOff + 30 > u8.length || dv.getUint32(localOff, true) !== 0x04034b50) {
      throw new Error('Corrupted DOCX local header');
    }
    const lNameLen = dv.getUint16(localOff + 26, true);
    const lExtraLen = dv.getUint16(localOff + 28, true);
    const dataStart = localOff + 30 + lNameLen + lExtraLen;
    if (dataStart > u8.length || compSize > u8.length - dataStart) throw new Error('Corrupted DOCX payload');
    const raw = u8.subarray(dataStart, dataStart + compSize);
    let xmlBytes;
    if (method === 0) {
      if (raw.byteLength > MAX_DOCX_XML_BYTES) throw new Error('DOCX XML exceeds 32 MiB limit');
      xmlBytes = raw;
    } else if (method === 8 && typeof DecompressionStream !== 'undefined') {
      const ds = new DecompressionStream('deflate-raw');
      const w = ds.writable.getWriter();
      const r = ds.readable.getReader();
      const writePromise = (async () => {
        try {
          await w.write(raw);
          await w.close();
        } catch {}
      })();
      const parts = [];
      let total = 0;
      try {
        while (true) {
          const { value, done } = await r.read();
          if (done) break;
          total += value.byteLength;
          if (total > MAX_DOCX_XML_BYTES) {
            await r.cancel('DOCX XML exceeds 32 MiB limit').catch(() => {});
            await w.abort('DOCX XML exceeds 32 MiB limit').catch(() => {});
            throw new Error('DOCX XML exceeds 32 MiB limit');
          }
          parts.push(value);
        }
      } finally {
        await writePromise;
      }
      xmlBytes = new Uint8Array(total);
      let pos = 0;
      for (const p of parts) { xmlBytes.set(p, pos); pos += p.byteLength; }
    } else {
      throw new Error('Browser does not support DOCX decompression');
    }
    const xml = new DOMParser().parseFromString(dec.decode(xmlBytes), 'application/xml');
    if (xml.getElementsByTagName('parsererror').length > 0) throw new Error('Malformed XML in DOCX');
    const paras = [];
    for (const p of xml.getElementsByTagName('w:p')) {
      let line = '';
      const walk = node => {
        for (const ch of node.childNodes) {
          if (ch.nodeType === 1) {
            const ln = ch.localName || ch.nodeName;
            if (ln === 't') line += ch.textContent || '';
            else if (ln === 'br') line += '\n';
            else if (ln === 'tab') line += '\t';
            else walk(ch);
          }
        }
      };
      walk(p);
      if (line.trim()) paras.push(line.trim());
    }
    return paras.join('\n\n');
  }
  throw new Error('word/document.xml not found in DOCX');
}

const bgIndexQueue = [];
let bgIndexRunning = false;

async function processBgIndexQueue() {
  if (bgIndexRunning) return;
  bgIndexRunning = true;
  try {
    while (bgIndexQueue.length) {
      const job = bgIndexQueue.shift();
      const { doc, cacheKey } = job;
      const chunks = doc.chunks;
      const BATCH = 2;
      let okAll = true;
      let errMsg = '';
      let done = chunks.filter(ch => ch.vec instanceof Float32Array && ch.vec.length > 0).length;
      for (let b = 0; b < chunks.length; b += BATCH) {
        if (!docs.some(d => d.id === doc.id)) { okAll = false; break; }
        // Yield politely while a chat completion is actively generating
        while (controller) {
          await new Promise(r => setTimeout(r, 250));
          if (!docs.some(d => d.id === doc.id)) { okAll = false; break; }
        }
        if (!okAll) break;
        const slice = chunks.slice(b, b + BATCH).filter(ch => !(ch.vec instanceof Float32Array && ch.vec.length > 0));
        if (!slice.length) continue;
        setDocStatus(`${t('indexingVec')} ${doc.name}… ${done}/${chunks.length} (BM25 ready)`);
        let vecs = null;
        for (let attempt = 0; attempt < 2; attempt++) {
          try {
            vecs = await fetchEmbeddings(slice.map(ch => ch.text), 'document');
            break;
          } catch (e) {
            errMsg = e && e.message ? e.message : 'Embedding error';
            if (attempt === 0) await new Promise(r => setTimeout(r, 300));
          }
        }
        if (!vecs) {
          okAll = false;
          break;
        }
        for (let k = 0; k < slice.length && k < vecs.length; k++) {
          if (vecs[k].length > 0) { slice[k].vec = vecs[k]; done++; }
        }
        // Yield to UI event loop between micro-batches
        await new Promise(r => setTimeout(r, 10));
      }
      if (okAll && done === chunks.length && docs.some(d => d.id === doc.id)) {
        doc.vecError = '';
        const dim = chunks[0].vec.length;
        const flat = new Float32Array(chunks.length * dim);
        for (let i = 0; i < chunks.length; i++) flat.set(chunks[i].vec, i * dim);
        if (cacheKey) await idbPutVectors(cacheKey, { dim, count: chunks.length, flat });
        setDocStatus(`✓ ${doc.name} · ${doc.pages}p · ${chunks.length} chunks · ${done} vec (RRF)`);
      } else if (!okAll && errMsg && docs.some(d => d.id === doc.id)) {
        doc.vecError = errMsg;
        setDocStatus(`! ${doc.name}: BM25 only (${errMsg})`, true, doc.id);
      }
    }
  } finally {
    bgIndexRunning = false;
  }
}

async function addFilesToDocs(fileList) {
  for (const f of fileList) {
    const ext = (f.name.split('.').pop() || '').toLowerCase();
    const maxBytes = (ext === 'pdf' || ext === 'docx') ? 16 * 1024 * 1024 : 2 * 1024 * 1024;
    if (f.size > maxBytes) {
      setDocStatus(`${f.name}: too large (max ${maxBytes / (1024 * 1024)} MiB)`, true);
      continue;
    }
    try {
      let txt = '', pages = 0, isPaged = false;
      const t0 = performance.now();
      if (ext === 'pdf') {
        setDocStatus(`Extracting ${f.name}…`);
        setTelStateKey('readingPdf', false);
        const headers = authHeaders({ 'Content-Type': 'application/pdf', 'X-Filename': encodeURIComponent(f.name) });
        const res = await fetch('/v1/extract', { method: 'POST', headers, body: await f.arrayBuffer() });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error?.message || `HTTP ${res.status}`);
        txt = data.text || '';
        pages = data.pages || 1;
        isPaged = true;
      } else if (ext === 'docx') {
        setDocStatus(`Extracting ${f.name}…`);
        txt = await extractDocxText(await f.arrayBuffer());
        pages = Math.max(1, Math.round(txt.length / 2200));
      } else {
        txt = await f.text();
        if (txt.includes('\x00')) throw new Error('Binary file not supported (use PDF, DOCX, or text)');
        pages = Math.max(1, Math.round(txt.length / 2200));
      }
      const chunks = chunkDocument(f.name, txt, isPaged);
      if (!chunks.length) throw new Error('No readable text found in document');

      const doc = {
        id: 'd_' + Date.now() + '_' + Math.random().toString(36).slice(2, 5),
        name: f.name, size: txt.length, pages, chunks, cacheKey: '', vecError: ''
      };
      chunks.forEach(ch => { ch.docId = doc.id; });
      let cacheHit = false;
      let cacheKey = '';
      if (embedReady) {
        const contentHash = await hashTextHex(txt);
        cacheKey = `${contentHash}|${embedModel}|${embedDim}|${CHUNK_PARAMS_TAG}`;
        doc.cacheKey = cacheKey;
        const cached = await idbGetVectors(cacheKey);
        if (cached && cached.count === chunks.length && cached.dim > 0 && cached.flat &&
            cached.flat.length === chunks.length * cached.dim) {
          const flat = cached.flat instanceof Float32Array ? cached.flat : new Float32Array(cached.flat);
          for (let i = 0; i < chunks.length; i++) {
            chunks[i].vec = flat.subarray(i * cached.dim, (i + 1) * cached.dim);
          }
          cacheHit = true;
        }
      }

      // Immediately make document available for chat (instant BM25 or cached Hybrid RRF)
      docs.push(doc);
      ragEnabled = true;
      $('ragBtn').classList.add('active');
      renderDocs();
      const ms = Math.round(performance.now() - t0);
      if (cacheHit) {
        setDocStatus(`✓ ${f.name} · ${pages}p · ${chunks.length} chunks · ${chunks.length} vec (cache, ${ms} ms)`);
      } else if (embedReady) {
        setDocStatus(`✓ ${f.name} · ${pages}p · ${chunks.length} chunks (BM25 ready · indexing vectors…)`);
        bgIndexQueue.push({ doc, cacheKey });
        processBgIndexQueue();
      } else {
        setDocStatus(`✓ ${f.name} · ${pages}p · ${chunks.length} chunks (${ms} ms)`);
      }
      if (!controller) setTelStateKey('ready', false);
    } catch (err) {
      setDocStatus(`${f.name}: ${err.message}`, true);
      if (!controller) setTelStateKey('ready', false);
    }
  }
}

// --- Telemetry & Sparkline ---
function renderSparkline() {
  const line = $('sparkLine');
  const area = $('sparkArea');
  if (!speedHistory.length) {
    line.setAttribute('d', '');
    area.setAttribute('d', '');
    return;
  }
  const pts = speedHistory.length === 1 ? [speedHistory[0], speedHistory[0]] : speedHistory.slice(-24);
  const W = 220, H = 42, pad = 4;
  const minV = Math.min(...pts) * 0.85;
  const maxV = Math.max(...pts) * 1.08 + 0.1;
  const span = Math.max(maxV - minV, 1);
  const coords = pts.map((v, i) => [
    (i / (pts.length - 1)) * W,
    H - pad - ((v - minV) / span) * (H - pad * 2)
  ]);
  let d = `M ${coords[0][0].toFixed(1)} ${coords[0][1].toFixed(1)}`;
  for (let i = 1; i < coords.length; i++) {
    const [x0, y0] = coords[i - 1];
    const [x1, y1] = coords[i];
    const mx = ((x0 + x1) / 2).toFixed(1);
    d += ` Q ${x0.toFixed(1)} ${y0.toFixed(1)}, ${mx} ${((y0 + y1) / 2).toFixed(1)}`;
  }
  const last = coords[coords.length - 1];
  d += ` L ${last[0].toFixed(1)} ${last[1].toFixed(1)}`;
  line.setAttribute('d', d);
  area.setAttribute('d', `${d} L ${W} ${H + 4} L 0 ${H + 4} Z`);
}

function setTelStateKey(key, isErr = false) {
  curTelStateKey = key;
  curTelErr = isErr;
  $('telState').textContent = t(key);
  $('telDot').classList.toggle('err', isErr);
}

function updateTopPills(cachedToks, ctxUsed) {
  const kv = $('kvPill');
  kv.textContent = `KV HIT · ${cachedToks} tok`;
  kv.classList.toggle('hit', cachedToks > 0);
  const fmt = n => n >= 1000 ? (n / 1000).toFixed(1) + 'k' : String(n);
  $('ctxPill').textContent = `ctx ${fmt(ctxUsed)} / ${ctxMax}`;
}

function pollHealth(first = false) {
  fetch('/health', { headers: authHeaders() }).then(async r => {
    if (r.status === 401) {
      setTelStateKey('authReq', true);
      $('modelName').textContent = t('authReq');
      if (first) renderActiveChat();
      return;
    }
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return r.json();
  }).then(d => {
    if (!d) return;
    modelId = d.model || 'lutcore';
    ctxMax = d.ctx || 0;
    isMaple = !!d.is_maple;
    if (ctxMax > 0) maxTokEl.max = String(Math.max(2048, ctxMax));
    if (!maxTokCustom && typeof d.default_max_tokens === 'number' && d.default_max_tokens >= 16) {
      maxTokEl.value = String(d.default_max_tokens);
    }
    const prevEmbed = embedReady;
    embedReady = !!d.embed_ready;
    embedModel = d.embed_model || '';
    embedDim = d.embed_dim || 0;
    if (first || prevEmbed !== embedReady) updateRagModeUI();
    if (first) {
      thinkEnabled = !!d.thinking;
      $('thinkBtn').classList.toggle('active', thinkEnabled);
      $('thinkBtn').style.display = isMaple ? '' : 'none';
      $('verPill').textContent = 'v' + (d.version || '0.3');
    }
    $('modelName').textContent = modelId;
    if (!controller) setTelStateKey('ready', false);
    if (typeof d.rss_mib === 'number' && d.rss_mib > 0) {
      const usedG = d.rss_mib / 1024;
      const totG = (d.mem_total_mib || 16384) / 1024;
      $('telMemUsed').textContent = usedG.toFixed(1);
      $('telMemTot').textContent = `/ ${totG.toFixed(0)} GiB`;
      $('memFill').style.width = Math.min(100, (usedG / Math.max(totG, 1)) * 100).toFixed(1) + '%';
      $('telSwap').textContent = `Swap: ${(d.swap_mib || 0).toFixed(0)} MiB`;
    }
    $('hwIsa').textContent = `${d.isa || 'AVX2'} · ${d.threads || 3}T`;
    $('hwTemp').textContent = (typeof d.temp_c === 'number' && d.temp_c > 0)
      ? `${d.temp_c.toFixed(1)}°C` : (lang === 'pl' ? 'CPU Gotowy' : 'CPU Ready');
    if (d.last_prefill_tps > 0) $('telPrefill').textContent = `Prefill: ${d.last_prefill_tps.toFixed(0)} tok/s`;
    if (d.last_decode_tps > 0 && !speedHistory.length) {
      $('telDecode').textContent = d.last_decode_tps.toFixed(1);
      speedHistory.push(d.last_decode_tps);
      renderSparkline();
    }
    updateTopPills(d.cached_tokens || 0, d.ctx_used || 0);
    if (first) renderActiveChat();
  }).catch(() => {
    setTelStateKey('offline', true);
    $('modelName').textContent = t('serverOffline');
    if (first) renderActiveChat();
  });
}

// --- Markdown Renderer (XSS-safe + Inline Citation Pills when sources exist) ---
function formatInline(s, hasSources = false) {
  let out = esc(s);
  const codes = [];
  out = out.replace(/`([^`\n]+)`/g, (_, c) => {
    codes.push(`<code>${c}</code>`);
    return `\x00C${codes.length - 1}\x00`;
  });
  out = out.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  out = out.replace(/~~([^~]+)~~/g, '<del>$1</del>');
  out = out.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>');
  if (hasSources) {
    out = out.replace(/\[(\d+)\](?:\s*p\.?\d+)?/g, (m, n) => `<button type="button" class="cite-pill" data-cite="${n}">${m}</button>`);
  }
  out = out.replace(/\x00C(\d+)\x00/g, (_, i) => codes[+i]);
  return out;
}

function renderBlocks(text, hasSources = false) {
  const lines = text.split('\n');
  let html = '', inUl = false, inOl = false, inTable = false, pBuf = [];
  const flushP = () => {
    if (pBuf.length) { html += '<p>' + pBuf.map(x => formatInline(x, hasSources)).join('<br>') + '</p>'; pBuf = []; }
  };
  const closeLists = () => {
    if (inUl) { html += '</ul>'; inUl = false; }
    if (inOl) { html += '</ol>'; inOl = false; }
    if (inTable) { html += '</tbody></table>'; inTable = false; }
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line.trim()) {
      flushP();
      let j = i + 1;
      while (j < lines.length && !lines[j].trim()) j++;
      const nextLine = j < lines.length ? lines[j] : '';
      const keepOl = inOl && /^\s*\d+\.\s+/.test(nextLine);
      const keepUl = inUl && /^\s*[-*•]\s+/.test(nextLine);
      if (!keepOl && !keepUl) closeLists();
      continue;
    }
    if (/^\s*---+\s*$/.test(line)) { flushP(); closeLists(); html += '<hr>'; continue; }
    const h = line.match(/^(#{1,3})\s+(.*)$/);
    if (h) { flushP(); closeLists(); html += `<h${h[1].length}>${formatInline(h[2], hasSources)}</h${h[1].length}>`; continue; }
    const bq = line.match(/^>\s?(.*)$/);
    if (bq) { flushP(); closeLists(); html += `<blockquote>${formatInline(bq[1], hasSources)}</blockquote>`; continue; }
    if (line.includes('|') && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      flushP(); closeLists();
      const cells = line.trim().replace(/^\||\|$/g, '').split('|');
      html += '<table><thead><tr>' + cells.map(c => `<th>${formatInline(c.trim(), hasSources)}</th>`).join('') + '</tr></thead><tbody>';
      inTable = true; i++; continue;
    }
    if (inTable && line.includes('|')) {
      const cells = line.trim().replace(/^\||\|$/g, '').split('|');
      html += '<tr>' + cells.map(c => `<td>${formatInline(c.trim(), hasSources)}</td>`).join('') + '</tr>';
      continue;
    } else if (inTable) { closeLists(); }
    const ul = line.match(/^\s*[-*•]\s+(.*)$/);
    if (ul) {
      flushP(); if (inOl) { html += '</ol>'; inOl = false; }
      if (!inUl) { html += '<ul>'; inUl = true; }
      html += `<li>${formatInline(ul[1], hasSources)}</li>`; continue;
    }
    const ol = line.match(/^\s*(\d+)\.\s+(.*)$/);
    if (ol) {
      flushP(); if (inUl) { html += '</ul>'; inUl = false; }
      if (!inOl) {
        const startNum = parseInt(ol[1], 10);
        html += (startNum > 1) ? `<ol start="${startNum}">` : '<ol>';
        inOl = true;
      }
      html += `<li>${formatInline(ol[2], hasSources)}</li>`; continue;
    }
    closeLists();
    pBuf.push(line);
  }
  flushP(); closeLists();
  return html;
}

function renderMarkdownBody(text, streaming = false, hasSources = false) {
  const parts = text.split(/```/);
  let html = '';
  for (let i = 0; i < parts.length; i++) {
    if (i % 2 === 0) {
      if (parts[i]) html += renderBlocks(parts[i], hasSources);
    } else {
      const nl = parts[i].indexOf('\n');
      const codeLang = nl >= 0 ? parts[i].slice(0, nl).trim() : '';
      const code = nl >= 0 ? parts[i].slice(nl + 1) : parts[i];
      html += `<div class="code-wrap"><div class="code-hdr"><span>${esc(codeLang || 'code')}</span><button type="button" data-copy-code>${esc(t('copy'))}</button></div><pre><code>${esc(code)}</code></pre></div>`;
    }
  }
  if (streaming) html += '<span class="cursor" aria-hidden="true"></span>';
  return html;
}

function stripThinking(text) {
  const idx = text.indexOf('</think>');
  return idx >= 0 ? text.slice(idx + 8).trim() : text.trim();
}

function renderMarkdown(text, streaming = false, thinkSec = null, hasSources = false) {
  const closeIdx = text.indexOf('</think>');
  if (closeIdx >= 0) {
    const thought = text.slice(0, closeIdx).replace(/^\s*<think>\s*/, '').trim();
    const answer = text.slice(closeIdx + 8).replace(/^\s+/, '');
    let html = '';
    if (thought) {
      const dur = thinkSec !== null ? ` (${thinkSec.toFixed(1)}s)` : '';
      html += `<details class="think"><summary>${esc(t('thought'))}${dur}</summary><div class="think-body">${esc(thought)}</div></details>`;
    }
    html += renderMarkdownBody(answer, streaming, hasSources);
    return html;
  }
  if ((thinkEnabled || text.startsWith('<think>')) && text.length > 0) {
    const thought = text.replace(/^\s*<think>\s*/, '');
    const dur = thinkSec !== null ? ` ${thinkSec.toFixed(1)}s` : '';
    return `<details class="think"${streaming ? ' open' : ''}><summary>${esc(streaming ? t('thinking') + dur : t('thought') + dur)}</summary><div class="think-body">${esc(thought)}</div></details>`;
  }
  return renderMarkdownBody(text, streaming, hasSources);
}

function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
  return new Promise((resolve, reject) => {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.cssText = 'position:fixed;left:-9999px;top:0';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy') ? resolve() : reject(); }
    catch (e) { reject(e); }
    finally { document.body.removeChild(ta); }
  });
}

function speakText(text) {
  if (!('speechSynthesis' in window)) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  window.speechSynthesis.speak(u);
}

function lastChatSources(chat) {
  if (!chat) return [];
  if (Array.isArray(chat.sources) && chat.sources.length) return chat.sources.slice();
  if (!Array.isArray(chat.messages)) return [];
  for (let i = chat.messages.length - 1; i >= 0; i--) {
    const s = chat.messages[i]?.ragSources;
    if (Array.isArray(s) && s.length) return s.slice();
  }
  return [];
}

function fnv1aTextHex(str) {
  let h1 = 0x811c9dc5, h2 = 0x9e3779b9;
  for (let i = 0; i < str.length; i++) {
    const c = str.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193);
    h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b);
  }
  return (h1 >>> 0).toString(16).padStart(8, '0') + (h2 >>> 0).toString(16).padStart(8, '0') + '_' + str.length;
}

function sourceFingerprint(s) {
  return `${s.docId || ''}|${s.docName || ''}|${s.loc || ''}|${fnv1aTextHex(s.text || '')}`;
}

// Registers retrieved chunks into chat's monotonic citation table ([1], [2], ..., [N]).
// Returns array of { idx (1-based), source, isNew }.
function registerChatSources(chat, chunks) {
  if (!Array.isArray(chat.sources)) chat.sources = lastChatSources(chat).map(s => ({ docId: s.docId || '', docName: s.docName, loc: s.loc, text: s.text }));
  const byFp = new Map();
  chat.sources.forEach((s, i) => byFp.set(sourceFingerprint(s), i + 1));
  const out = [];
  for (const ch of chunks) {
    const fp = sourceFingerprint(ch);
    let idx = byFp.get(fp);
    let isNew = false;
    if (!idx) {
      const clean = { docId: ch.docId || '', docName: ch.docName, loc: ch.loc, text: ch.text };
      chat.sources.push(clean);
      idx = chat.sources.length;
      byFp.set(fp, idx);
      isNew = true;
    }
    out.push({ idx, source: chat.sources[idx - 1], isNew });
  }
  return out;
}

function charsSinceLastRagInjection(chat) {
  if (!chat || !Array.isArray(chat.messages)) return Infinity;
  let chars = 0;
  for (let i = chat.messages.length - 1; i >= 0; i--) {
    const m = chat.messages[i];
    if (m.role === 'user' && m.display) return chars; // previous user turn injected RAG
    chars += (m.content || '').length;
  }
  return Infinity;
}

function buildNumberedRagContext(entries) {
  if (!entries || !entries.length) return null;
  return entries.map(e => `[${e.idx}] (${e.source.docName}, ${e.source.loc}):\n${e.source.text}`).join('\n\n');
}

function renderActiveChat() {
  const c = activeChat();
  chatEl.innerHTML = '';
  if (!c || !c.messages.length) {
    const starters = t('starters');
    const desc = t('welcomeDesc').replace('{model}', esc(modelId));
    chatEl.innerHTML = `
      <div class="welcome">
        <div class="welcome-icon">${LOGO_SVG}</div>
        <h1>lutcore · Local AI</h1>
        <p>${desc}</p>
        <div class="chips">${starters.map((s, i) => `<button type="button" class="chip" data-starter="${i}">${esc(s[0])}</button>`).join('')}</div>
      </div>`;
    chatEl.querySelectorAll('[data-starter]').forEach(btn => {
      btn.onclick = () => {
        const prompt = starters[+btn.dataset.starter][1];
        inputEl.value = prompt;
        autoGrow();
        inputEl.focus();
        if (!prompt.endsWith('\n\n')) send();
      };
    });
    return;
  }
  c.messages.forEach((m, idx) => appendMsgNode(m.role, m.display || m.content, idx, m.tps, m.thinkSec, !!(m.ragSources && m.ragSources.length), m.finishReason || null));
  chatWrap.scrollTop = chatWrap.scrollHeight;
}

function renderTruncBanner(finishReason) {
  if (finishReason !== 'length') return '';
  return `<div class="trunc-banner"><span>${esc(t('truncWarn'))}</span><div class="trunc-actions"><button type="button" class="trunc-btn" data-continue-msg>${esc(t('continueBtn'))}</button><button type="button" class="trunc-btn" data-open-settings>${esc(t('openSettings'))}</button></div></div>`;
}

function appendMsgNode(role, text, idx, tps = null, thinkSec = null, hasSources = false, finishReason = null) {
  const wb = chatEl.querySelector('.welcome');
  if (wb) wb.remove();
  const row = document.createElement('div');
  row.className = 'msg-row ' + role;
  row.dataset.idx = String(idx);
  if (role === 'user') {
    row.innerHTML = `<div class="msg-bubble user">${esc(text)}</div>`;
  } else {
    row.innerHTML = `
      <div class="msg-avatar" aria-hidden="true">${LOGO_SVG}</div>
      <div class="msg-content">
        <div class="body">${renderMarkdown(text, false, thinkSec, hasSources)}</div>
        <div class="trunc-slot">${renderTruncBanner(finishReason)}</div>
        <div class="msg-foot">
          <button type="button" class="foot-btn" data-copy-msg>${COPY_SVG} ${esc(t('copy'))}</button>
          <button type="button" class="foot-btn" data-listen-msg>${LISTEN_SVG} ${esc(t('listen'))}</button>
          <button type="button" class="foot-btn" data-regen>${REGEN_SVG} ${esc(t('regenerate'))}</button>
          <span class="turn-tps">${tps ? `${tps} tok/s` : ''}</span>
        </div>
      </div>`;
  }
  chatEl.appendChild(row);
  return row;
}

function isNearBottom() {
  return (chatWrap.scrollHeight - chatWrap.scrollTop - chatWrap.clientHeight) < 120;
}

function autoGrow() {
  inputEl.style.height = 'auto';
  inputEl.style.height = Math.min(inputEl.scrollHeight, 160) + 'px';
}

function fmtEta(sec) {
  if (!isFinite(sec) || sec <= 0.1) return '<1s';
  if (sec < 60) return `~${sec.toFixed(1)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `~${m}m ${s}s`;
}

async function runGeneration(rowEl, injectedRag = false, ragSources = null) {
  const c = activeChat();
  const genChatId = c.id;
  const hasSrc = !!(ragSources && ragSources.length);
  const body = rowEl.querySelector('.body');
  const tpsEl = rowEl.querySelector('.turn-tps');
  const ctrl = new AbortController();
  controller = ctrl;
  sendBtn.textContent = t('stop');
  sendBtn.classList.add('stop');
  setTelStateKey('prefill', false);

  const pfCard = $('prefillCard');
  let pfState = null;
  let pfTick = null;
  let tFirst = 0;
  const renderPrefillUI = () => {
    if (!pfState || tFirst || genChatId !== activeChatId) return;
    const elapsed = (performance.now() - pfState.updatedAt) / 1000;
    const estRem = Math.max(0, pfState.eta_s - elapsed);
    const estDone = Math.min(pfState.total, Math.round(pfState.done + elapsed * pfState.tps));
    const pct = pfState.total > 0 ? Math.min(99, Math.round((estDone / pfState.total) * 100)) : 0;
    const etaTxt = fmtEta(estRem);
    const showDocLabel = injectedRag && pfState.total > 64;
    pfCard.classList.remove('hidden');
    $('telPfTitle').textContent = showDocLabel ? t('readingDoc') : t('readingCtx');
    $('telPfEta').textContent = etaTxt;
    $('telPfFill').style.width = pct + '%';
    $('telPfSub').textContent = `${estDone} / ${pfState.total} tok · ${pfState.tps.toFixed(0)} tok/s` +
      (pfState.cached > 0 ? ` · KV ${pfState.cached}` : '');
    if (pfState.tps > 0) $('telPrefill').textContent = `Prefill: ${pfState.tps.toFixed(0)} tok/s`;
    body.innerHTML = `
      <div class="pf-box">
        <div class="pf-row">
          <span>${esc(showDocLabel ? t('readingDocDots') : t('readingPromptDots'))}</span>
          <span class="pf-eta">${etaTxt} ${esc(t('left'))}</span>
        </div>
        <div class="pf-bar"><div class="pf-fill" style="width:${pct}%"></div></div>
        <div class="pf-sub">${estDone} / ${pfState.total} tok (${pct}%) · ${pfState.tps.toFixed(0)} tok/s${pfState.cached > 0 ? ` · KV ${pfState.cached}` : ''}</div>
      </div>`;
  };
  const stopPrefillUI = () => {
    if (pfTick) { clearInterval(pfTick); pfTick = null; }
    pfCard.classList.add('hidden');
  };

  const reqMessages = [];
  const sysText = sysPromptEl.value.trim();
  if (sysText) reqMessages.push({ role: 'system', content: sysText });
  for (const m of c.messages) reqMessages.push({ role: m.role, content: m.content });

  const headers = authHeaders({ 'Content-Type': 'application/json' });
  let thinkDoneSec = null, full = '', toks = 0, paintTimer = null, lastPaint = 0;
  let serverTimings = null, serverUsage = null, finishReason = null;

  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers,
      signal: ctrl.signal,
      body: JSON.stringify({
        model: modelId,
        messages: reqMessages,
        stream: true,
        max_tokens: parseInt(maxTokEl.value, 10) || 2048,
        temperature: Math.max(0, Math.min(2, parseFloat(tempEl.value) || 0.0)),
        top_p: 0.95,
        top_k: 40,
        min_p: 0.05,
        repeat_penalty: parseFloat(rpEl.value) || 1.0,
        enable_thinking: thinkEnabled
      })
    });
    if (!res.ok) {
      let errMsg = `HTTP ${res.status}`;
      try { const j = await res.json(); if (j.error?.message) errMsg = j.error.message; } catch {}
      throw new Error(errMsg);
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    const paintNow = () => {
      paintTimer = null;
      lastPaint = performance.now();
      if (genChatId !== activeChatId) return;
      const curThink = thinkDoneSec !== null ? thinkDoneSec : (tFirst ? (lastPaint - tFirst) / 1000 : 0);
      const pin = isNearBottom();
      body.innerHTML = renderMarkdown(full, true, curThink, hasSrc);
      const tb = body.querySelector('.think-body');
      if (tb && thinkDoneSec === null) tb.scrollTop = tb.scrollHeight;
      if (pin) chatWrap.scrollTop = chatWrap.scrollHeight;
      const dt = (lastPaint - tFirst) / 1000;
      if (dt > 0.12 && toks > 2) {
        const curTps = (toks - 1) / dt;
        tpsEl.textContent = `${curTps.toFixed(1)} tok/s`;
        $('telDecode').textContent = curTps.toFixed(1);
        speedHistory.push(curTps);
        if (speedHistory.length > 24) speedHistory.shift();
        renderSparkline();
      }
    };
    const schedulePaint = () => {
      const now = performance.now();
      if (now - lastPaint >= 65) {
        if (paintTimer) { clearTimeout(paintTimer); paintTimer = null; }
        paintNow();
      } else if (!paintTimer) {
        paintTimer = setTimeout(paintNow, 65 - (now - lastPaint));
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true }).replace(/\r\n/g, '\n');
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const rawFrame = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        let evName = 'message';
        let dataLine = '';
        for (const ln of rawFrame.split('\n')) {
          if (ln.startsWith('event:')) evName = ln.slice(6).trim();
          else if (ln.startsWith('data:')) dataLine += ln.slice(5).trim();
        }
        if (!dataLine || dataLine === '[DONE]') continue;
        try {
          const obj = JSON.parse(dataLine);
          if (evName === 'progress' && obj.phase === 'prefill') {
            pfState = {
              done: obj.done || 0,
              total: obj.total || 0,
              cached: obj.cached || 0,
              tps: obj.tps || 1,
              eta_s: obj.eta_s || 0,
              updatedAt: performance.now()
            };
            updateTopPills(obj.cached || 0, obj.prompt_total || 0);
            renderPrefillUI();
            if (!pfTick) pfTick = setInterval(renderPrefillUI, 250);
            continue;
          }
          if (obj.timings) serverTimings = obj.timings;
          if (obj.usage) serverUsage = obj.usage;
          const fr = obj.choices?.[0]?.finish_reason;
          if (fr) finishReason = fr;
          const delta = obj.choices?.[0]?.delta?.content || '';
          if (delta) {
            if (!tFirst) {
              tFirst = performance.now();
              stopPrefillUI();
              setTelStateKey('generating', false);
            }
            full += delta;
            toks++;
            if (thinkDoneSec === null && full.includes('</think>')) {
              thinkDoneSec = (performance.now() - tFirst) / 1000;
            }
            schedulePaint();
          }
        } catch {}
      }
    }
    stopPrefillUI();
    if (paintTimer) { clearTimeout(paintTimer); paintTimer = null; }
    if (!full) {
      rowEl.remove();
      setTelStateKey('ready', false);
      return;
    }
    const dt = tFirst ? Math.max((performance.now() - tFirst) / 1000, 0.01) : 0.01;
    const finalTps = serverTimings?.predicted_per_second
      ? Number(serverTimings.predicted_per_second).toFixed(1)
      : (toks > 1 ? ((toks - 1) / dt).toFixed(1) : (toks / dt).toFixed(1));
    if (genChatId === activeChatId) {
      body.innerHTML = renderMarkdown(full, false, thinkDoneSec, hasSrc);
      const truncSlot = rowEl.querySelector('.trunc-slot');
      if (truncSlot) truncSlot.innerHTML = renderTruncBanner(finishReason);
      tpsEl.textContent = `${finalTps} tok/s`;
    }
    $('telDecode').textContent = finalTps;
    if (serverTimings?.prompt_per_second) {
      $('telPrefill').textContent = `Prefill: ${Number(serverTimings.prompt_per_second).toFixed(0)} tok/s`;
    }
    if (serverTimings && serverUsage) {
      updateTopPills(serverTimings.cached_tokens || 0, serverUsage.total_tokens || 0);
    }
    c.messages.push({
      role: 'assistant',
      content: full,
      tps: finalTps,
      thinkSec: thinkDoneSec,
      ragSources: hasSrc ? ragSources : null,
      finishReason
    });
    savePrefs();
    setTelStateKey('ready', false);
    pollHealth(false);
    if (voiceEnabled && full) speakText(stripThinking(full));
  } catch (e) {
    stopPrefillUI();
    if (genChatId !== activeChatId) return;
    if (full) {
      body.innerHTML = renderMarkdown(full, false, thinkDoneSec, hasSrc);
      c.messages.push({ role: 'assistant', content: full, thinkSec: thinkDoneSec, ragSources: hasSrc ? ragSources : null });
      savePrefs();
    } else if (e.name === 'AbortError') {
      rowEl.remove();
    } else {
      body.innerHTML = `<p style="color:var(--danger)">${esc(e.message)}</p>`;
    }
    setTelStateKey(e.name === 'AbortError' ? 'ready' : 'error', e.name !== 'AbortError');
  } finally {
    stopPrefillUI();
    if (paintTimer) { clearTimeout(paintTimer); paintTimer = null; }
    if (controller === ctrl) {
      controller = null;
      sendBtn.textContent = t('send');
      sendBtn.classList.remove('stop');
    }
  }
}

async function send() {
  if (controller) { controller.abort(); return; }
  const text = inputEl.value.trim();
  if (!text) return;
  const c = activeChat();
  if (!c.messages.length) {
    c.title = text.slice(0, 34) + (text.length > 34 ? '…' : '');
    renderChatList();
  }
  let ragSources = null;
  let injectedRag = false;
  let userContent = text;
  if (ragEnabled && docs.length) {
    const hits = await searchHybrid(text, 3);
    if (hits.length) {
      const entries = registerChatSources(c, hits.map(h => h.chunk));
      lastSources = c.sources.slice();
      ragSources = lastSources;
      renderSources();
      const newEntries = entries.filter(e => e.isNew);
      // Inject new chunks with monotonic [idx], OR refresh existing chunks if >1400 chars (~400+ tok) elapsed (Maple SWA-512 guard)
      const toInject = newEntries.length > 0
        ? entries
        : (charsSinceLastRagInjection(c) >= 1400 ? entries : []);
      if (toInject.length > 0) {
        const ragCtx = buildNumberedRagContext(toInject);
        const citeNums = toInject.map(e => `[${e.idx}]`).join(', ');
        userContent =
          `Use the following retrieved document excerpts to answer accurately. Cite sources inline ONLY using their exact numbers (${citeNums}); do NOT append a separate "Sources:" or "Źródła:" section at the end of your reply. If the answer is not in the excerpts, say so.\n\n` +
          ragCtx + '\n\nUser question:\n' + text;
        injectedRag = true;
      }
    } else {
      lastSources = lastChatSources(c);
      ragSources = lastSources.length ? lastSources : null;
      renderSources();
    }
  }
  inputEl.value = '';
  autoGrow();
  c.messages.push(injectedRag ? { role: 'user', content: userContent, display: text } : { role: 'user', content: text });
  savePrefs();
  appendMsgNode('user', text, c.messages.length - 1);
  const rowEl = appendMsgNode('assistant', '', c.messages.length, null, null, !!ragSources);
  chatWrap.scrollTop = chatWrap.scrollHeight;
  await runGeneration(rowEl, injectedRag, ragSources);
}

// --- Event Listeners ---
$('newChatBtn').onclick = () => createChat(true);
$('addDocsBtn').onclick = () => docInput.click();
$('attachBtn').onclick = () => docInput.click();
docInput.onchange = () => { if (docInput.files?.length) addFilesToDocs(docInput.files); docInput.value = ''; };

$('modelPill').onclick = () => settingsDrawer.classList.toggle('open');
$('thinkBtn').onclick = () => {
  thinkEnabled = !thinkEnabled;
  $('thinkBtn').classList.toggle('active', thinkEnabled);
};
$('voiceBtn').onclick = () => {
  voiceEnabled = !voiceEnabled;
  $('voiceBtn').classList.toggle('active', voiceEnabled);
  if (!voiceEnabled && 'speechSynthesis' in window) window.speechSynthesis.cancel();
};
$('langBtn').onclick = () => {
  lang = (lang === 'pl') ? 'en' : 'pl';
  applyLangUI();
  savePrefs();
};
$('themeBtn').onclick = () => {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  applyTheme(next, true);
};
$('telBtn').onclick = () => {
  if (window.innerWidth <= 1040) {
    const open = appEl.classList.toggle('tel-open');
    $('scrim').classList.toggle('show', open);
    $('telBtn').classList.toggle('active', open);
  } else {
    const hidden = appEl.classList.toggle('tel-hidden');
    $('telBtn').classList.toggle('active', !hidden);
  }
};
$('mobMenuBtn').onclick = () => {
  const open = appEl.classList.toggle('sb-open');
  $('scrim').classList.toggle('show', open);
};
$('scrim').onclick = () => {
  appEl.classList.remove('sb-open', 'tel-open');
  $('scrim').classList.remove('show');
};
$('ragBtn').onclick = () => {
  if (!docs.length) { docInput.click(); return; }
  ragEnabled = !ragEnabled;
  $('ragBtn').classList.toggle('active', ragEnabled);
};
$('exportBtn').onclick = () => {
  const c = activeChat();
  if (!c || !c.messages.length) return;
  const md = c.messages.map(m => `## ${m.role === 'user' ? 'User' : 'lutcore'}\n\n${m.role === 'user' ? (m.display || m.content) : stripThinking(m.content)}\n`).join('\n---\n\n');
  const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `lutcore-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-')}.md`;
  a.click();
  URL.revokeObjectURL(a.href);
};

chatListEl.addEventListener('click', e => {
  const del = e.target.closest('[data-del-cid]');
  if (del) {
    e.stopPropagation();
    const id = del.dataset.delCid;
    if (activeChatId === id && controller) controller.abort();
    chats = chats.filter(c => c.id !== id);
    if (!chats.length) createChat(false);
    if (activeChatId === id) {
      activeChatId = chats[0].id;
      lastSources = lastChatSources(chats[0]);
      renderSources();
    }
    savePrefs();
    renderChatList();
    renderActiveChat();
    return;
  }
  const item = e.target.closest('[data-cid]');
  if (item) {
    if (controller) controller.abort();
    activeChatId = item.dataset.cid;
    lastSources = lastChatSources(activeChat());
    renderSources();
    savePrefs();
    renderChatList();
    renderActiveChat();
    appEl.classList.remove('sb-open');
    $('scrim').classList.remove('show');
  }
});

docListEl.addEventListener('click', e => {
  const del = e.target.closest('[data-del-doc]');
  if (!del) return;
  docs = docs.filter(d => d.id !== del.dataset.delDoc);
  if (!docs.length) { ragEnabled = false; $('ragBtn').classList.remove('active'); }
  renderDocs();
});

sourcesListEl.addEventListener('click', e => {
  const card = e.target.closest('.src-card');
  if (card) card.classList.toggle('expanded');
});

chatEl.addEventListener('click', e => {
  const cite = e.target.closest('[data-cite]');
  if (cite) {
    const c = activeChat();
    const chatSrc = lastChatSources(c);
    if (chatSrc.length) {
      lastSources = chatSrc;
      renderSources();
    }
    const idx = cite.dataset.cite;
    const card = sourcesListEl.querySelector(`[data-src-idx="${idx}"]`);
    if (card) {
      card.classList.add('hl', 'expanded');
      card.scrollIntoView({ block: 'nearest' });
      setTimeout(() => card.classList.remove('hl'), 1500);
    }
    return;
  }
  const codeBtn = e.target.closest('[data-copy-code]');
  if (codeBtn) {
    const code = codeBtn.closest('.code-wrap')?.querySelector('pre code')?.textContent || '';
    copyText(code).then(() => { codeBtn.textContent = t('copied'); setTimeout(() => { codeBtn.textContent = t('copy'); }, 1200); }).catch(() => {});
    return;
  }
  const msgBtn = e.target.closest('[data-copy-msg]');
  if (msgBtn) {
    const row = msgBtn.closest('.msg-row');
    const c = activeChat();
    const raw = c?.messages[Number(row?.dataset.idx)]?.content || '';
    copyText(stripThinking(raw)).then(() => {
      msgBtn.lastChild.textContent = ' ' + t('copied');
      setTimeout(() => { msgBtn.lastChild.textContent = ' ' + t('copy'); }, 1200);
    }).catch(() => {});
    return;
  }
  const listenBtn = e.target.closest('[data-listen-msg]');
  if (listenBtn) {
    const row = listenBtn.closest('.msg-row');
    const c = activeChat();
    const raw = c?.messages[Number(row?.dataset.idx)]?.content || '';
    speakText(stripThinking(raw));
    return;
  }
  const regenBtn = e.target.closest('[data-regen]');
  if (regenBtn && !controller) {
    const row = regenBtn.closest('.msg-row');
    const c = activeChat();
    const idx = Number(row?.dataset.idx);
    if (c && idx === c.messages.length - 1 && c.messages[idx]?.role === 'assistant') {
      const prev = c.messages[idx];
      const savedSources = prev.ragSources || null;
      c.messages.pop();
      if (savedSources && savedSources.length) {
        lastSources = savedSources;
        renderSources();
      }
      row.querySelector('.body').innerHTML = '';
      const ts = row.querySelector('.trunc-slot');
      if (ts) ts.innerHTML = '';
      row.querySelector('.turn-tps').textContent = '';
      runGeneration(row, false, savedSources);
    }
    return;
  }
  const contBtn = e.target.closest('[data-continue-msg]');
  if (contBtn && !controller) {
    inputEl.value = t('continuePrompt');
    autoGrow();
    send();
    return;
  }
  const setBtn = e.target.closest('[data-open-settings]');
  if (setBtn) {
    settingsDrawer.classList.add('open');
    maxTokEl.focus();
    if (typeof maxTokEl.select === 'function') maxTokEl.select();
  }
});

maxTokEl.addEventListener('change', () => { maxTokCustom = true; savePrefs(); });
[tempEl, rpEl, sysPromptEl].forEach(el => el.addEventListener('change', savePrefs));
apiKeyEl.addEventListener('change', () => pollHealth(true));
sendBtn.onclick = send;
inputEl.addEventListener('input', autoGrow);
inputEl.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } });
document.addEventListener('keydown', e => { if (e.key === 'Escape' && controller) controller.abort(); });

// Drag & drop documents onto sidebar
document.addEventListener('dragover', e => e.preventDefault());
document.addEventListener('drop', e => {
  e.preventDefault();
  if (e.dataTransfer?.files?.length) addFilesToDocs(e.dataTransfer.files);
});

loadPrefs();
lastSources = lastChatSources(activeChat());
applyLangUI();
renderChatList();
renderDocs();
renderSources();
pollHealth(true);
setInterval(() => { if (!controller) pollHealth(false); }, 6000);
</script>
</body>
</html>)LUTCORE_UI";

} // namespace nem
