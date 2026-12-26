(() => {
  const T = JSON.parse(document.getElementById('i18n').textContent);
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const fmt = (n, d = 0) => new Intl.NumberFormat(T.lang, { minimumFractionDigits: d, maximumFractionDigits: d }).format(n).replace('-', '−');
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const fill = (el) => el.style.setProperty('--p', `${((el.value - el.min) / (el.max - el.min)) * 100}%`);

  /* Race: text appears at the benchmarked pace */
  {
    const panes = $$('.pane').map((el) => {
      const text = $('[data-shown]', el).textContent;
      const ends = [];
      let at = 0;
      for (const m of text.match(new RegExp(`\\s?\\S{1,${T.race.chunk}}`, 'g'))) ends.push((at += m.length));
      return { el, id: el.dataset.pane, text, ends, shown: $('[data-shown]', el), rest: $('[data-rest]', el), bar: $('[data-bar]', el), count: $('[data-count]', el) };
    });
    let mode = 'closed', raf = 0;
    const draw = (p, sec) => {
      const tps = T.race.data[mode][p.id].tps;
      const total = p.ends.length;
      const n = Math.min(total, Math.floor(sec * tps));
      if (n !== p.n) {
        p.n = n;
        const cut = n ? p.ends[n - 1] : 0;
        p.shown.textContent = p.text.slice(0, cut);
        p.rest.textContent = p.text.slice(cut);
        p.bar.style.transform = `scaleX(${n / total})`;
      }
      const done = n === total;
      p.el.classList.toggle('running', !done);
      const u = T.units || { tok: 'tok', sec: 's', min: 'min' };
      p.count.textContent = done ? T.race.done.replace('{t}', `${fmt(total / tps, 1)} ${u.sec}`) : `${n} ${u.tok}, ${fmt(sec, 1)} ${u.sec}`;
      return done;
    };
    const setMode = () => panes.forEach((p) => {
      const c = T.race.data[mode][p.id];
      $('[data-tps]', p.el).textContent = fmt(c.tps, 2);
      $('[data-cond]', p.el).textContent = T.race.threads[c.threads];
    });
    const play = () => {
      cancelAnimationFrame(raf);
      const t0 = performance.now();
      const tick = (now) => {
        const done = panes.map((p) => draw(p, Math.max(0, now - t0) / 1000));
        if (!done.every(Boolean)) raf = requestAnimationFrame(tick);
      };
      tick(t0);
    };
    $('[data-replay]').onclick = play;
    $$('[name=cool]').forEach((r) => {
      r.checked = r.value === mode;
      r.onchange = () => { mode = r.value; setMode(); if (calm) panes.forEach((p) => draw(p, 1e4)); else play(); };
    });
    if (calm) panes.forEach((p) => draw(p, 1e4));
    else {
      panes.forEach((p) => draw(p, 0));
      new IntersectionObserver((e, io) => { if (e[0].isIntersecting) { io.disconnect(); play(); } }, { threshold: 0.2 }).observe($('.panes'));
    }
  }

  /* Time to wait for an answer */
  {
    const len = $('#len'), out = $('.slider output b'), cells = $$('[data-tps].wait');
    const u = T.units || { tok: 'tok', sec: 's', min: 'min' };
    const time = (s) => { s = Math.round(s); return s < 60 ? `${s} ${u.sec}` : `${Math.floor(s / 60)} ${u.min} ${s % 60} ${u.sec}`; };
    const upd = () => { fill(len); out.textContent = fmt(+len.value); cells.forEach((c) => { c.textContent = time(len.value / c.dataset.tps); }); };
    len.oninput = upd; upd();
  }

  /* Vec-LUT: same arithmetic as prepare_veclut_act_range() for one activation pair */
  {
    const W = [-1, 0, 1], xs = $$('[data-x]'), eq = $('.eq');
    const sq = (w) => `<i class="${w > 0 ? 'p' : w < 0 ? 'm' : 'z'}">${w > 0 ? '+' : w < 0 ? '−' : '0'}</i>`;
    const pair = (c) => [W[c % 3], W[Math.floor(c / 3)]];
    const glyph = (c) => `<span class="w" aria-hidden="true">${pair(c).map(sq).join('')}</span>`;
    const label = (c) => pair(c).map((w) => (w > 0 ? '+1' : w < 0 ? '−1' : '0')).join(', ');
    let seed = 7;
    const rnd = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
    const rows = Array.from({ length: 32 }, () => Math.floor(rnd() * 9));
    let sel = 0;
    const cells = Array.from({ length: 9 }, (_, c) => {
      const b = document.createElement('button');
      b.type = 'button'; b.innerHTML = `${glyph(c)}<span></span>`;
      b.onclick = () => { rows[sel] = c; draw(); };
      return b;
    });
    $('.cells').append(...cells);
    const lanes = rows.map((_, i) => {
      const b = document.createElement('button');
      b.type = 'button'; b.onclick = () => { sel = i; draw(); };
      return b;
    });
    $('.lanes').append(...lanes);
    const s2 = (n) => (n < 0 ? `(${fmt(n, 2)})` : fmt(n, 2));
    const draw = () => {
      const x = xs.map((e) => +e.value);
      xs.forEach((e) => { fill(e); e.nextElementSibling.textContent = fmt(+e.value, 2); });
      const scale = (Math.abs(x[0]) + Math.abs(x[1])) / 127;
      const exact = (c) => { const [a, b] = pair(c); return a * x[0] + b * x[1]; };
      const table = cells.map((_, c) => (scale ? Math.round(exact(c) / scale) + 0 : 0));
      const cur = rows[sel];
      cells.forEach((b, c) => {
        b.lastChild.textContent = fmt(table[c] || 0);
        b.classList.toggle('on', c === cur);
        b.setAttribute('aria-pressed', c === cur);
        b.setAttribute('aria-label', `${label(c)}: ${fmt(table[c] || 0)}`);
      });
      lanes.forEach((b, i) => {
        const c = rows[i];
        b.innerHTML = `${glyph(c)}<span>${fmt(table[c] || 0)}</span>`;
        b.classList.toggle('on', i === sel);
        b.classList.toggle('same', i !== sel && c === cur);
        b.setAttribute('aria-pressed', i === sel);
        b.setAttribute('aria-label', `${T.how.row} ${i + 1}: ${label(c)}, ${fmt(table[c] || 0)}`);
      });
      const [a, b] = pair(cur), v = table[cur] || 0;
      eq.innerHTML = `${T.how.read}: ${fmt(v)} × ${fmt(scale, 4)} = <b>${fmt(v * scale || 0, 3)}</b><br>${T.how.exact}: ${s2(a).replace(/[.,]00/, '')} × ${s2(x[0])} + ${s2(b).replace(/[.,]00/, '')} × ${s2(x[1])} = <b>${fmt(exact(cur) || 0, 3)}</b>`;
    };
    xs.forEach((e) => { e.oninput = draw; });
    draw();
  }

  /* Compatibility check: CPU flags as in install.sh */
  {
    const form = $('.check'), box = $('.verdict'), C = T.check, area = $('textarea', form);
    const upd = () => {
      const f = new FormData(form), os = f.get('os'), cpu = f.get('cpu'), ram = +f.get('ram');
      const why = [];
      let v = 'yes';
      const worst = (n) => { const o = ['yes', 'tight', 'unsure', 'no']; if (o.indexOf(n) > o.indexOf(v)) v = n; };
      if (os !== 'linux') { worst('no'); why.push(C.osNo); }
      const words = area.value.toLowerCase().split(/[^a-z0-9_]+/).filter(Boolean);
      const pasted = words.length > 0 && $('.paste').open;
      if (cpu === 'arm') { worst('no'); why.push(C.arm); }
      else if (pasted) {
        if (!words.includes('flags') && !words.includes('fpu')) { worst('unsure'); why.push(C.flagsBad); }
        else {
          const miss = T.isa.filter((i) => !words.includes(i));
          if (miss.length) { worst('no'); why.push(C.missing.replace('{f}', miss.join(', ').toUpperCase())); } else why.push(C.flagsOk);
        }
      } else if (cpu === 'unknown') { worst('unsure'); why.push(C.unknown); }
      else if (cpu === 'core') why.push(C.core);
      if (ram < 8) { worst('no'); why.push(C.ram8); }
      else if (ram < 10) { worst('tight'); why.push(C.ram8); }
      else if (ram < 16 && v !== 'no') { worst('tight'); why.push(C.ram12); }
      else if (v !== 'no') why.push(C.ramOk);
      if (v === 'yes' || v === 'tight') why.push(cpu === 'n100' ? C.n100 : C.speed, C.disk);
      box.dataset.v = v;
      $('strong', box).textContent = C.verdict[v];
      $('ul', box).replaceChildren(...why.map((w) => Object.assign(document.createElement('li'), { textContent: w })));
    };
    form.oninput = upd; form.onsubmit = (e) => e.preventDefault();
    $('.paste').ontoggle = upd;
    upd();
  }

  /* Copy buttons and distribution picker */
  $$('[data-copy]').forEach((b) => {
    b.onclick = async () => {
      const code = $('code', b.parentElement);
      try { await navigator.clipboard.writeText(code.textContent); b.textContent = T.install.copied; b.classList.add('ok'); }
      catch { getSelection().selectAllChildren(code); b.textContent = T.install.copyFail; }
      clearTimeout(b.t); b.t = setTimeout(() => { b.textContent = T.install.copy; b.classList.remove('ok'); }, 1800);
    };
  });
  $$('.distros button').forEach((b, _, all) => {
    b.onclick = () => { all.forEach((o) => o.setAttribute('aria-pressed', o === b)); $('.code code', b.closest('li')).textContent = b.dataset.cmd; };
  });

  /* FAQ search: tolerates inflected words and missing Polish diacritics */
  {
    const norm = (s) => s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/ł/g, 'l');
    const words = (s) => norm(s).match(/[a-z0-9]+/g) || [];
    const stop = new Set(T.faq.stop.split(' '));
    const hit = (a, b) => {
      if (a === b) return 1;
      const min = Math.min(a.length, b.length), max = Math.max(a.length, b.length);
      if (min < 3 || /\d/.test(a + b)) return 0;
      let n = 0;
      while (n < min && a[n] === b[n]) n++;
      if (n === min && n >= (a.length <= b.length ? 3 : 4)) return 0.8;
      return n >= 4 && n / max >= 0.55 ? 0.6 : 0;
    };
    const docs = $$('.answers details').map((el) => ({
      el, home: el.parentElement,
      q: words($('summary', el).textContent).filter((w) => !stop.has(w)), k: words(el.dataset.k), a: words($('div', el).textContent),
    }));
    const best = (w, list) => list.reduce((m, x) => Math.max(m, hit(w, x)), 0);
    const search = (query) => {
      const all = words(query), key = all.filter((w) => !stop.has(w));
      const qs = [...new Set(key)];
      if (!qs.length) return [];
      const s = docs.map((d) => ({ d, n: 0, strong: 0 }));
      for (const w of qs) {
        const v = docs.map((d) => [Math.max(best(w, d.q) * 3, best(w, d.k) * 3), best(w, d.a)]);
        const idf = Math.log(1 + docs.length / (1 + v.filter(([t]) => t > 0).length));
        v.forEach(([t, a], i) => { s[i].n += (t + a * 0.5) * idf; s[i].strong += t ? 1 : 0; });
      }
      const ok = s.filter((x) => x.strong).sort((a, b) => b.n - a.n);
      return ok.filter((x) => x.n >= ok[0].n * 0.45).slice(0, 5).map((x) => x.d);
    };
    const input = $('#q'), hits = $('.hits'), found = $('.found'), empty = $('.empty'), groups = $$('.qgroup');
    const order = groups.map((g) => [g, $$('details', g)]);
    const restore = () => { order.forEach(([g, items]) => g.append(...items)); };
    const reset = () => { restore(); docs.forEach((d) => { d.el.open = false; }); groups.forEach((g) => { g.hidden = false; }); found.hidden = empty.hidden = true; };
    let last = '';
    const run = () => {
      const q = input.value.trim();
      if (q === last) return;
      last = q;
      if (norm(q).length < 3) return reset();
      const res = search(q);
      restore();
      docs.forEach((d) => { d.el.open = d === res[0]; });
      groups.forEach((g) => { g.hidden = true; });
      hits.append(...res.map((d) => d.el));
      found.hidden = false;
      empty.hidden = res.length > 0;
      const n = res.length;
      $('p', found).textContent = n ? T.faq.found[new Intl.PluralRules(T.lang).select(n)].replace('{n}', n) : '';
      if (!n) $('a', empty).href = `${T.repo}/issues/new?title=${encodeURIComponent(q)}`;
    };
    let timer;
    input.oninput = () => { clearTimeout(timer); timer = setTimeout(run, 140); };
    const go = () => {
      clearTimeout(timer); run();
      if (innerWidth <= 1000 && last) $('.answers').scrollIntoView({ block: 'start' });
    };
    input.form.onsubmit = (e) => { e.preventDefault(); go(); };
    $$('[data-try]').forEach((b) => { b.onclick = () => { input.value = b.textContent; go(); }; });
    $('[data-clear]').onclick = () => { input.value = ''; run(); input.focus({ preventScroll: true }); };
    const openHash = () => {
      if (location.hash.length <= 1) return;
      let id = '';
      try { id = decodeURIComponent(location.hash.slice(1)); } catch { return; }
      const el = document.getElementById(id);
      if (el && el.matches('.answers details')) { el.open = true; el.scrollIntoView({ block: 'center' }); }
    };
    addEventListener('hashchange', openHash); openHash();
  }
})();
