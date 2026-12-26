import { AUTHOR, BENCH, DISTROS, ISA, MODEL, RACE, REPO, SUPPORT } from './data.mjs';

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const strip = (s) => s.replace(/<\/(p|li)>/g, ' ').replace(/<[^>]+>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&').replace(/\s+/g, ' ').trim();

export function render(t, { base, css, js, siteUrl, path, otherPath, otherHref }) {
  const nf = (n, d = 2) => new Intl.NumberFormat(t.lang, { minimumFractionDigits: d, maximumFractionDigits: d }).format(n);
  const range = (v, d) => (v ? v.map((x) => nf(x, d)).join('–') : null);
  const copyBtn = `<button class="copy" type="button" data-copy>${t.install.copy}</button>`;
  const none = `<span class="none">${t.results.none}</span>`;
  const chips = (name, opts, checked) => Object.entries(opts).map(([v, l]) =>
    `<label class="chip"><input type="radio" name="${name}" value="${v}"${v === checked ? ' checked' : ''}><span>${l}</span></label>`).join('');

  const maxAvg = Math.max(1, ...BENCH.map((b) => b.avgMax ?? b.avg));
  const benchRow = (b) => {
    const cond = [t.results.mode[b.mode], b.threads && t.results.threads[b.threads]].filter(Boolean).join(', ');
    return `<tr class="${b.engine === 'lutcore' ? 'is-lut' : ''}">
<th scope="row"><b>${b.engine}</b><span>${cond}</span></th>
<td class="avg"><span class="bar" style="--f:${Math.min(1, b.avg / maxAvg).toFixed(3)}"></span><b>${range(b.avgMax ? [b.avg, b.avgMax] : [b.avg], 2)}</b></td>
<td data-l="${t.results.cols.p50}">${range(b.p50, 2) ?? none}</td>
<td data-l="${t.results.cols.best}">${b.best ? nf(b.best) : none}</td>
<td data-l="${t.results.cols.temp}">${b.temp ? `${Math.min(...b.temp)}–${Math.max(...b.temp)}°C` : none}</td>
<td class="wait" data-l="${t.results.cols.wait}" data-tps="${b.avg}"></td></tr>`;
  };

  const pane = (id, name) => `<article class="pane pane-${id}" data-pane="${id}">
<header><strong>${name}</strong><span data-cond>${t.race.threads[RACE.closed[id].threads]}</span><b><span data-tps>${nf(RACE.closed[id].tps)}</span> tok/s</b></header>
<p><span data-shown>${esc(t.race.text)}</span><span data-rest class="rest" aria-hidden="true"></span></p>
<footer aria-hidden="true"><span class="track"><i data-bar></i></span><span data-count></span></footer></article>`;

  const step = (s, i) => {
    const code = i === 0
      ? `<div class="distros" role="group" aria-label="${t.install.distro}">${DISTROS.map(([n, c], k) => `<button type="button" aria-pressed="${k === 0}" data-cmd="${esc(c)}">${n}</button>`).join('')}</div>`
      : '';
    return `<li><div><h3>${s.h}</h3><p>${s.p}</p></div><div>${code}<div class="code"><pre tabindex="0"><code>${esc(s.code ?? DISTROS[0][1])}</code></pre>${copyBtn}</div></div></li>`;
  };

  const faqItems = t.faq.groups.flatMap((g) => g.items);
  // Stable identifiers let both languages describe the same person, site and program.
  const id = (name) => ({ '@id': siteUrl ? `${siteUrl}#${name}` : `${REPO}#${name}` });
  const page = siteUrl ? `${siteUrl}${path}` : undefined;
  const byAuthor = { author: id('author'), creator: id('author'), copyrightHolder: id('author'), copyrightYear: 2026 };
  const jsonld = {
    '@context': 'https://schema.org',
    '@graph': [
      { '@type': 'Person', ...id('author'), name: AUTHOR.name, givenName: 'Marcin', familyName: 'Titkin', url: AUTHOR.url, sameAs: [AUTHOR.github] },
      { '@type': 'WebSite', ...id('website'), name: 'lutcore', url: siteUrl || undefined, inLanguage: ['en', 'pl'], publisher: id('author'), ...byAuthor },
      {
        '@type': 'SoftwareApplication', ...id('software'), name: 'lutcore', description: t.description, url: siteUrl || REPO,
        applicationCategory: 'DeveloperApplication', operatingSystem: 'Linux', isAccessibleForFree: true,
        processorRequirements: 'x86-64-v3 (AVX2, FMA, BMI1, BMI2, MOVBE) + F16C', memoryRequirements: '16 GB', storageRequirements: '10 GiB',
        softwareHelp: { '@type': 'CreativeWork', url: `${REPO}/blob/main/QUICKSTART.md` }, license: 'https://www.gnu.org/licenses/agpl-3.0.html',
        image: siteUrl ? `${siteUrl}og-${t.lang}.png` : undefined,
        offers: { '@type': 'Offer', price: 0, priceCurrency: 'USD' }, ...byAuthor,
      },
      { '@type': 'SoftwareSourceCode', ...id('code'), name: 'lutcore', codeRepository: REPO, programmingLanguage: 'C++', license: 'https://www.gnu.org/licenses/agpl-3.0.html', targetProduct: id('software'), ...byAuthor },
      {
        '@type': ['WebPage', 'FAQPage'], '@id': page ? `${page}#page` : `${REPO}#page-${t.lang}`, url: page, name: t.title, description: t.description, inLanguage: t.lang,
        isPartOf: id('website'), about: id('software'), author: id('author'),
        mainEntity: faqItems.map((f) => ({ '@type': 'Question', name: strip(f.q), acceptedAnswer: { '@type': 'Answer', text: strip(f.a) } })),
      },
    ],
  };
  const client = { lang: t.lang, repo: REPO, race: { data: RACE, threads: t.race.threads, done: t.race.done, chunk: t.race.chunk }, how: { row: t.how.row, read: t.how.read, exact: t.how.exact }, check: { ...t.check.r, verdict: t.check.verdict }, isa: ISA, install: { copy: t.install.copy, copied: t.install.copied, copyFail: t.install.copyFail }, faq: { found: t.faq.found, stop: t.faq.stop } };
  const json = (o) => JSON.stringify(o).replace(/</g, '\\u003c');

  return `<!doctype html>
<html lang="${t.lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${t.title}</title>
<meta name="description" content="${esc(t.description)}">
<meta name="author" content="${AUTHOR.name}">
<meta name="robots" content="index,follow,max-image-preview:large,max-snippet:-1">
<meta name="theme-color" content="#14f0a0">
<link rel="author" href="${AUTHOR.url}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="lutcore">
<meta property="og:locale" content="${t.locale}">
<meta property="og:locale:alternate" content="${t.lang === 'en' ? 'pl_PL' : 'en_US'}">
<meta property="og:title" content="${esc(t.title)}">
<meta property="og:description" content="${esc(t.description)}">
${siteUrl ? `<link rel="canonical" href="${siteUrl}${path}">
<link rel="alternate" hreflang="${t.lang}" href="${siteUrl}${path}">
<link rel="alternate" hreflang="${t.nav.other.toLowerCase()}" href="${siteUrl}${otherPath}">
<link rel="alternate" hreflang="x-default" href="${siteUrl}">
<meta property="og:url" content="${siteUrl}${path}">
<meta property="og:image" content="${siteUrl}og-${t.lang}.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="${esc(t.ogAlt)}">
<meta name="twitter:card" content="summary_large_image">` : ''}
<link rel="icon" href="${base}favicon.svg" type="image/svg+xml">
<link rel="preload" href="${base}fonts/archivo-latin.woff2" as="font" type="font/woff2" crossorigin>
<script>document.documentElement.classList.add('js')</script>
<style>${css.replaceAll('@base/', base)}</style>
<script type="application/ld+json">${json(jsonld)}</script>
</head>
<body>
<a class="skip" href="#main">${t.skip}</a>
<div class="hero">
<nav class="wrap" aria-label="lutcore">
<a class="mark" href="${base}${path}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M0 0h7v7H0zM17 0h7v7h-7zM8.500 8.500h7v7h-7zM0 17h7v7H0zM8.500 17h7v7h-7z"/><path class="o" d="M9 .5h6v6H9zM.5 9h6v6h-6zM17.500 9h6v6h-6zM17.500 17.500h6v6h-6z"/></svg>lutcore</a>
<div><a href="#results">${t.nav.results}</a><a href="#how">${t.nav.how}</a><a href="#install">${t.nav.install}</a><a class="keep" href="#faq">${t.nav.faq}</a><a class="keep" href="${otherHref}" hreflang="${t.nav.other.toLowerCase()}" aria-label="${t.nav.otherLabel}">${t.nav.other}</a></div>
</nav>
<header class="wrap intro">
<h1>${t.h1.map((l) => `<span>${l}</span>`).join(' ')}</h1>
<div><p>${t.lead}</p><p class="cta"><a class="btn" href="#install">${t.ctaInstall}</a><a class="btn ghost" href="${REPO}">${t.ctaCode}</a></p></div>
</header>
<section class="wrap race" aria-label="${t.race.label}">
<div class="race-bar"><fieldset class="seg"><legend class="vh">${t.race.conditions}</legend>${chips('cool', { closed: t.race.closed, fan: t.race.fan, maple: t.race.maple }, 'closed')}</fieldset><button class="btn small" type="button" data-replay>${t.race.replay}</button></div>
<div class="panes">${pane('lut', 'lutcore')}${pane('llama', 'llama.cpp')}</div>
<p class="note">${t.race.note}</p>
</section>
</div>
<main id="main">

<section class="wrap block" id="results">
<div class="head"><h2>${t.results.h2}</h2><p>${t.results.lead}</p></div>
<div class="slider js-only"><label for="len">${t.results.slider}</label><input id="len" type="range" min="50" max="2000" step="50" value="500"><output for="len"><b></b> ${t.results.tokens}</output></div>
<table>
<caption>${t.results.caption}</caption>
<thead><tr>${['engine', 'avg', 'p50', 'best', 'temp', 'wait'].map((c) => `<th scope="col" class="c-${c}">${t.results.cols[c]}</th>`).join('')}</tr></thead>
${['closed', 'fan', 'maple'].map((g) => `<tbody><tr class="group"><th colspan="6" scope="rowgroup">${t.results.group[g]}</th></tr>${BENCH.filter((b) => b.cooling === g).map(benchRow).join('')}</tbody>`).join('')}
</table>
<p class="note">${t.results.note}</p>
<div class="quality"><h3>${t.results.qualityH}</h3><div>${t.results.quality.map((p) => `<p>${p}</p>`).join('')}</div></div>
</section>

<section class="dark" id="how"><div class="wrap block">
<div class="head"><h2>${t.how.h2}</h2><p>${t.how.lead}</p></div>
<div class="lut js-only">
<div class="lut-side">
<fieldset class="acts"><legend>${t.how.act}</legend>
<label><span>x<sub>0</sub></span><input type="range" min="-1" max="1" step="0.01" value="0.62" data-x="0"><output></output></label>
<label><span>x<sub>1</sub></span><input type="range" min="-1" max="1" step="0.01" value="-0.35" data-x="1"><output></output></label></fieldset>
<h3>${t.how.table}</h3>
<div class="cells" role="group" aria-label="${t.how.table}"></div>
<p class="note">${t.how.tableHint}</p>
</div>
<div class="lut-main">
<h3>${t.how.rows}</h3>
<div class="lanes" role="group" aria-label="${t.how.rows}"></div>
<p class="eq" aria-live="polite"></p>
<p class="note">${t.how.rowsHint}</p>
</div>
</div>
<h3 class="rest-h">${t.how.restH}</h3>
<div class="gains">${t.how.rest.map((r) => {
    const max = r.bars && Math.max(...r.bars.map((b) => b[1]));
    return `<article><h4>${r.h}</h4><p>${r.p}</p>${r.bars ? `<ul>${r.bars.map(([l, v, s]) => `<li><span>${l}</span><i><b style="width:${(v / max * 100).toFixed(1)}%"></b></i><span>${s}</span></li>`).join('')}</ul>` : ''}</article>`;
  }).join('')}</div>
</div></section>

<section class="tint js-only" id="check"><div class="wrap block">
<div class="head"><h2>${t.check.h2}</h2><p>${t.check.lead}</p></div>
<form class="check">
<div>
<fieldset><legend>${t.check.os}</legend>${chips('os', t.check.osOpts, 'linux')}</fieldset>
<fieldset><legend>${t.check.cpu}</legend>${chips('cpu', t.check.cpuOpts, 'n100')}</fieldset>
<fieldset><legend>${t.check.ram}</legend>${chips('ram', { 8: '8 GB', 12: '12 GB', 16: '16 GB', 32: '32 GB+' }, '16')}</fieldset>
<details class="paste"><summary>${t.check.paste}</summary><p id="paste-hint">${t.check.pasteHint}</p>
<div class="code"><pre tabindex="0"><code>grep -m1 flags /proc/cpuinfo</code></pre>${copyBtn}</div>
<textarea rows="4" spellcheck="false" autocomplete="off" aria-label="${t.check.paste}" aria-describedby="paste-hint" placeholder="${t.check.placeholder}"></textarea></details>
</div>
<div class="verdict" role="status"><strong></strong><ul></ul></div>
</form>
</div></section>

<section class="wrap block" id="install">
<div class="head"><h2>${t.install.h2}</h2></div>
<ol class="steps">${t.install.steps.map(step).join('')}</ol>
</section>

<section class="mint" id="faq"><div class="wrap block faq">
<div class="ask"><h2>${t.faq.h2}</h2>
<form class="js-only" role="search"><label for="q">${t.faq.ask}</label>
<div class="field"><input id="q" type="search" autocomplete="off" enterkeyhint="search" placeholder="${t.faq.placeholder}"><button class="btn" type="submit">${t.faq.submit}</button></div>
<div class="try">${t.faq.try.map((q) => `<button type="button" data-try>${q}</button>`).join('')}</div>
<p class="note">${t.faq.note}</p></form></div>
<div class="answers">
<div class="found" hidden><p role="status"></p><button type="button" data-clear>${t.faq.clear}</button></div>
<div class="empty" hidden><p role="status">${t.faq.empty}</p><a class="btn" href="${REPO}/issues/new">${t.faq.issue}</a></div>
<div class="hits"></div>
${t.faq.groups.map((g) => `<section class="qgroup"><h3>${g.h}</h3>${g.items.map((f) => `<details id="${f.id}" data-k="${esc(f.k)}"><summary>${f.q}</summary><div>${f.a}</div></details>`).join('')}</section>`).join('')}
</div></div></section>
</main>
<footer class="dark foot"><div class="wrap"><p>${t.footer.license}<br>${t.footer.author} <a href="${AUTHOR.url}" rel="author">${AUTHOR.name}</a> © 2026</p><div><a href="${REPO}">${t.footer.code}</a><a href="${REPO}/blob/main/QUICKSTART.md">${t.footer.guide}</a><a href="${MODEL}">${t.footer.model}</a><a href="${SUPPORT}">${t.footer.support}</a></div></div></footer>
<script type="application/json" id="i18n">${json(client)}</script>
<script>${js}</script>
</body>
</html>
`;
}

export function renderNotFound(t, pl, css) {
  return `<!doctype html>
<html lang="${t.lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${t.notFound.title} | ${pl.notFound.title} | lutcore</title>
<meta name="robots" content="noindex">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<style>${css.replaceAll('@base/', '/')}</style>
</head>
<body class="lost"><main class="wrap"><h1>${t.notFound.title}</h1><p>${t.notFound.p}</p><p><a class="btn" href="/">${t.notFound.a}</a> <a class="btn ghost" href="/pl/">PL: ${pl.notFound.a}</a></p><hr style="margin:1.5rem 0;border:0;border-top:1px solid rgba(255,255,255,.15)"><section lang="pl"><h2>${pl.notFound.title}</h2><p>${pl.notFound.p}</p></section></main></body>
</html>
`;
}
