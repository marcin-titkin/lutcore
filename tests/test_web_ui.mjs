// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
// Zero-dependency Node.js regression suite for src/web_ui.html (DOCX, PDF X-Filename, BM25/Hybrid RAG, citations, offline check).

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const htmlPath = path.resolve(__dirname, "../src/web_ui.html");
const html = fs.readFileSync(htmlPath, "utf8");

const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
if (!scriptMatch) throw new Error("No <script> tag found in src/web_ui.html");
const js = scriptMatch[1];

// 1. Offline-first check: zero external URLs in Web UI
const extUrls = html.match(/https?:\/\/[^"'\s<>]+/g) || [];
if (extUrls.length) throw new Error("External URLs found in web_ui.html: " + extUrls.join(", "));
console.log("[PASS] JS: Zero external URLs in src/web_ui.html");

// 2. Minimal DOM sandbox executing the real embedded Web UI script
const noop = () => {};
const makeEl = () => ({
  textContent: "", innerHTML: "", value: "", style: {},
  classList: { add: noop, remove: noop, toggle: noop, contains: () => false },
  addEventListener: noop, querySelector: () => null, querySelectorAll: () => [],
  setAttribute: noop, appendChild: noop, scrollHeight: 0, scrollTop: 0
});
const els = new Map();
const getEl = id => { if (!els.has(id)) els.set(id, makeEl()); return els.get(id); };

const ctx = {
  console, Math, Date, Map, Set, Array, Object, String, Number, Boolean, RegExp, Error, Promise,
  Uint8Array, Float32Array, DataView, ArrayBuffer, TextDecoder, TextEncoder,
  DecompressionStream, Response, Headers, encodeURIComponent, decodeURIComponent,
  setTimeout, clearTimeout, setInterval: noop, clearInterval: noop,
  performance: { now: () => Date.now() },
  localStorage: { getItem: () => null, setItem: noop, removeItem: noop },
  document: {
    getElementById: getEl, querySelector: () => makeEl(), querySelectorAll: () => [],
    documentElement: { setAttribute: noop, dataset: {} },
    body: { appendChild: noop, removeChild: noop },
    createElement: makeEl, addEventListener: noop
  },
  window: { addEventListener: noop, isSecureContext: true, speechSynthesis: { cancel: noop, speak: noop } },
  navigator: {},
  fetch: async () => ({ ok: false, status: 503, json: async () => ({ error: { message: "Embed 503" } }) }),
  DOMParser: class {
    parseFromString(str) {
      return {
        getElementsByTagName(tag) {
          if (tag === "parsererror") return [];
          if (tag === "w:p") {
            const ms = [...str.matchAll(/<w:t>([^<]*)<\/w:t>/g)];
            return ms.map(x => ({ childNodes: [{ nodeType: 1, localName: "t", textContent: x[1] }] }));
          }
          return [];
        }
      };
    }
  }
};
vm.createContext(ctx);
vm.runInContext(js, ctx);

function makeDocx(xmlStr, fakeUncompSize = null) {
  const xmlBuf = Buffer.from(xmlStr, "utf8");
  const comp = zlib.deflateRawSync(xmlBuf);
  const fname = Buffer.from("word/document.xml");
  const uncomp = fakeUncompSize !== null ? fakeUncompSize : xmlBuf.length;

  const lfh = Buffer.alloc(30 + fname.length);
  lfh.writeUInt32LE(0x04034b50, 0);
  lfh.writeUInt16LE(20, 4);
  lfh.writeUInt16LE(8, 8);
  lfh.writeUInt32LE(comp.length, 18);
  lfh.writeUInt32LE(uncomp, 22);
  lfh.writeUInt16LE(fname.length, 26);
  fname.copy(lfh, 30);

  const cdOff = lfh.length + comp.length;
  const cdh = Buffer.alloc(46 + fname.length);
  cdh.writeUInt32LE(0x02014b50, 0);
  cdh.writeUInt16LE(20, 4);
  cdh.writeUInt16LE(20, 6);
  cdh.writeUInt16LE(8, 10);
  cdh.writeUInt32LE(comp.length, 20);
  cdh.writeUInt32LE(uncomp, 24);
  cdh.writeUInt16LE(fname.length, 28);
  cdh.writeUInt32LE(0, 42);
  fname.copy(cdh, 46);

  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(1, 8);
  eocd.writeUInt16LE(1, 10);
  eocd.writeUInt32LE(cdh.length, 12);
  eocd.writeUInt32LE(cdOff, 16);

  const full = Buffer.concat([lfh, comp, cdh, eocd]);
  return full.buffer.slice(full.byteOffset, full.byteOffset + full.byteLength);
}

// 3. Polish & emoji X-Filename header encoding
for (const name of ["umowa_łódź.pdf", "załącznik_żółć.pdf", "raport_😀.pdf"]) {
  const h = new Headers({ "X-Filename": encodeURIComponent(name) });
  if (decodeURIComponent(h.get("X-Filename")) !== name) throw new Error("Filename roundtrip failed: " + name);
}
console.log("[PASS] JS: Polish & emoji X-Filename encodeURIComponent works with Fetch Headers");

// 4. Large 2 MB XML DOCX completes fast (no DecompressionStream deadlock)
const bigXml = "<w:document><w:body><w:p><w:t>Hello</w:t></w:p>" + " ".repeat(2000000) + "<w:p><w:t>World</w:t></w:p></w:body></w:document>";
const t0 = Date.now();
const txt = await ctx.extractDocxText(makeDocx(bigXml));
const ms = Date.now() - t0;
if (!txt.includes("Hello") || !txt.includes("World")) throw new Error("DOCX text mismatch");
console.log(`[PASS] JS: 2 MB DOCX decompressed cleanly in ${ms} ms (no deadlock)`);

// 5. Zip-bomb (>32 MiB) rejected
let zipBombRejected = false;
try {
  await ctx.extractDocxText(makeDocx("<w:document/>", 40 * 1024 * 1024));
} catch (e) { zipBombRejected = /32 MiB/.test(e.message); }
if (!zipBombRejected) throw new Error("Zip-bomb was not rejected!");
console.log("[PASS] JS: DOCX >32 MiB zip-bomb rejected cleanly");

// 6. searchBM25("summarize needle", 3) preserves p3 lexical hit
vm.runInContext(`
  docs = [{
    id: "d1", name: "t.txt", pages: 1, size: 100,
    chunks: ["p1 alpha", "p2 beta", "p3 needle unique", "p4 gamma", "p5 delta", "p6 omega"]
      .map((s, i) => ({ docId: "d1", docName: "t.txt", loc: "p" + (i+1), text: s, tokens: tokenize(s) }))
  }];
`, ctx);
const res = vm.runInContext(`searchBM25("summarize needle", 3).map(x => x.chunk.loc)`, ctx);
if (res[0] !== "p3" || res.length !== 3) throw new Error("BM25 overview dropped needle: " + JSON.stringify(res));
console.log("[PASS] JS: searchBM25(\"summarize needle\", 3) kept p3 at #1:", res.join(","));

// 7. Citation [100] clickable & full-text sourceFingerprint collision-free
const citeHtml = vm.runInContext(`formatInline("See [99] and [100]", true)`, ctx);
if (!citeHtml.includes(`data-cite="99"`) || !citeHtml.includes(`data-cite="100"`)) {
  throw new Error("Citation [100] not clickable: " + citeHtml);
}
const fpDistinct = vm.runInContext(`
  const pfx = "A".repeat(80);
  sourceFingerprint({ docId: "d1", docName: "a.pdf", loc: "p1", text: pfx + "_v1" }) !==
  sourceFingerprint({ docId: "d1", docName: "a.pdf", loc: "p1", text: pfx + "_v2" })
`, ctx);
if (!fpDistinct) throw new Error("sourceFingerprint collided on identical 64-char prefix");
console.log("[PASS] JS: Citation [100] clickable & full-text sourceFingerprint collision-free");

// 8. Embedding 503 shows visible BM25-only error + Retry button
const errStatus = await vm.runInContext(`(async () => {
  embedReady = true;
  bgIndexQueue.push({ doc: docs[0], cacheKey: "k1" });
  await processBgIndexQueue();
  return { err: docs[0].vecError, html: $("docStatus").innerHTML };
})()`, ctx);
if (!errStatus.err || !errStatus.html.includes("data-retry-doc")) {
  throw new Error("Silent embedding error: " + JSON.stringify(errStatus));
}
console.log("[PASS] JS: Embedding 503 shows visible BM25-only error + Retry button");

// 9. Web UI sampling defaults & length-truncation banner
if (!html.includes('id="temp" type="number" value="0.60"') || !html.includes('id="rp" type="number" value="1.08"')) {
  throw new Error("Expected default temp=0.60 and rp=1.08 in src/web_ui.html");
}
const truncLen = vm.runInContext(`renderTruncBanner("length")`, ctx);
const truncStop = vm.runInContext(`renderTruncBanner("stop")`, ctx);
if (!truncLen.includes("data-continue-msg") || !truncLen.includes("data-open-settings") || truncStop !== "") {
  throw new Error("Unexpected truncation banner output: " + JSON.stringify({ truncLen, truncStop }));
}
console.log("[PASS] JS: Sampling defaults (temp=0.60, rp=1.08) and length-truncation banner verified");

console.log("\nALL WEB UI JS REGRESSION TESTS PASSED!");
