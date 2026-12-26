// Builds the site into website/dist. No dependencies: node website/build.mjs
// SITE_URL=https://example.com/ adds canonical and hreflang tags, social images and a sitemap. On Vercel the production domain is used.
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { render, renderNotFound } from './src/page.mjs';
import pl from './src/pl.mjs';
import en from './src/en.mjs';

const at = (p) => new URL(p, import.meta.url);
const read = (p) => readFileSync(at(p), 'utf8');
const css = read('src/style.css').replace(/\/\*[\s\S]*?\*\//g, '').replace(/\n\s*/g, '');
const js = read('src/app.js').replace(/^\s*\/\*.*\*\/\s*$/gm, '').replace(/^\s+/gm, '');
// Polish typography: keep one- and two-letter words off line ends.
const NO_GLUE = new Set(['k', 'stop', 'code', 'title', 'description', 'ogAlt', 'url', 'locale', 'lang']);
const glue = (v, key) => typeof v === 'string'
  ? (NO_GLUE.has(key) ? v : v.replace(/(?<=^|[\s(>])(i|w|z|o|u|a|na|do|po|od|za|ze|we)\s/gi, '$1\u00a0'))
  : Array.isArray(v) ? v.map((x) => glue(x, key))
  : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, glue(x, k)])) : v;
const { SITE_URL, VERCEL_PROJECT_PRODUCTION_URL: vercelHost } = process.env;
const siteUrl = (SITE_URL || (vercelHost ? `https://${vercelHost}` : '')).replace(/\/*$/, (m, i) => (i ? '/' : ''));

rmSync(at('dist'), { recursive: true, force: true });
mkdirSync(at('dist/pl'), { recursive: true });
cpSync(at('static'), at('dist'), { recursive: true });

for (const [t, o] of [
  [en, { file: 'index.html', base: './', path: '', otherPath: 'pl/', otherHref: 'pl/' }],
  [glue(pl), { file: 'pl/index.html', base: '../', path: 'pl/', otherPath: '', otherHref: '../' }],
]) {
  const html = render(t, { ...o, css, js, siteUrl });
  writeFileSync(at(`dist/${o.file}`), html);
  console.log(`${o.file}: ${(html.length / 1024).toFixed(1)} KB, gzip ${(gzipSync(html).length / 1024).toFixed(1)} KB`);
}

writeFileSync(at('dist/404.html'), renderNotFound(en, pl, css));
writeFileSync(at('dist/robots.txt'), `User-agent: *\nAllow: /\n${siteUrl ? `\nSitemap: ${siteUrl}sitemap.xml\n` : ''}`);
if (siteUrl) {
  const alternates = [['en', ''], ['pl', 'pl/'], ['x-default', '']]
    .map(([lang, p]) => `    <xhtml:link rel="alternate" hreflang="${lang}" href="${siteUrl}${p}"/>`).join('\n');
  const urls = ['', 'pl/'].map((p) => `  <url>\n    <loc>${siteUrl}${p}</loc>\n${alternates}\n  </url>`).join('\n');
  writeFileSync(at('dist/sitemap.xml'), `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">
${urls}
</urlset>
`);
}
