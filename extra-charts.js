/* extra-charts.js
   Tambahan untuk Dashboard DASS: heatmap korelasi, histogram, boxplot,
   donut jenis kelamin, perbandingan pendidikan.
   Cara pakai: unggah file ini ke repo (sejajar dengan index.html), lalu di index.html
   tambahkan SATU baris sebelum </body>:   <script src="extra-charts.js"></script>
   File ini tidak mengubah kode lama; ia memakai data & filter yang sudah ada. */
(function () {
  'use strict';
  if (typeof filtered !== 'function' || typeof ALL === 'undefined') {
    console.warn('extra-charts.js: letakkan baris <script> SETELAH script utama di index.html.'); return;
  }

  /* ---------- CSS tambahan (warna divergen: biru = negatif, merah = positif) ---------- */
  const st = document.createElement('style');
  st.textContent = `
:root{--dv-neg:#2370cd;--dv-pos:#ec4647;--dv-mid:#efefef}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){--dv-neg:#338ced;--dv-pos:#eb6263;--dv-mid:#383838}}
:root[data-theme="dark"]{--dv-neg:#338ced;--dv-pos:#eb6263;--dv-mid:#383838}
.xg{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:12px;margin-bottom:12px}
.xg .wide{grid-column:1/-1}
.sub3{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}
.sub3 h3{font-size:13px;margin:0 0 2px;font-weight:600}
.donut{display:flex;flex-wrap:wrap;gap:18px;align-items:center}
.donut ul{list-style:none;margin:0;padding:0;font-size:13px}
.donut li{margin:7px 0;display:flex;align-items:center;gap:8px}
.donut li i{width:10px;height:10px;border-radius:3px;display:inline-block;flex:none}
.donut li span{color:var(--tx2)}
.grad{height:10px;border-radius:5px;background:linear-gradient(90deg,var(--dv-neg),var(--dv-mid),var(--dv-pos));margin:10px 0 2px}
.glab{display:flex;justify-content:space-between;font-size:11px;color:var(--tx2)}
.seg2{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:6px}
`;
  document.head.appendChild(st);

  /* ---------- Kerangka kartu ---------- */
  const app = document.getElementById('app');
  const cards = app.querySelectorAll(':scope > section.card');
  const anchor = cards[cards.length - 1];
  const box = document.createElement('div');
  box.className = 'xg-wrap';
  box.innerHTML = `
<div class="xg">
  <section class="card"><h2>Komposisi jenis kelamin</h2>
    <p class="cap">Karakteristik responden sesuai filter</p><div id="xDonut"></div></section>
  <section class="card"><h2>Perbandingan menurut pendidikan</h2>
    <p class="cap">Rata-rata skor sebagai % dari skor maksimum, beserta ringkasan per jenjang</p>
    <div id="xEdu"></div><div style="overflow:auto;margin-top:10px"><table class="d wrapcell" id="xEduT"></table></div></section>
</div>
<div class="xg"><section class="card wide"><h2>Histogram skor DASS</h2>
  <p class="cap">Sebaran jumlah responden per rentang skor</p><div class="sub3" id="xHist"></div></section></div>
<div class="xg">
  <section class="card"><h2>Boxplot skor DASS</h2>
    <p class="cap">Kotak = Q1 sampai Q3, garis tebal = median, kumis = jangkauan wajar, titik = pencilan (di luar 1,5 × IQR)</p>
    <div class="seg2">
      <div class="seg" id="xBoxScale"><button data-k="d" aria-pressed="true">Depresi</button><button data-k="a" aria-pressed="false">Kecemasan</button><button data-k="s" aria-pressed="false">Stres</button></div>
      <div class="seg" id="xBoxGroup"><button data-k="usia" aria-pressed="true">Usia</button><button data-k="gender" aria-pressed="false">Jenis kelamin</button><button data-k="edu" aria-pressed="false">Pendidikan</button></div>
    </div><div id="xBox"></div></section>
  <section class="card"><h2>Korelasi antarvariabel</h2>
    <p class="cap">Koefisien Pearson (r). Merah = naik bersama, biru = berlawanan arah. Korelasi bukan sebab-akibat</p>
    <div id="xCorr"></div>
    <div class="grad"></div><div class="glab"><span>−1</span><span>0</span><span>+1</span></div></section>
</div>`;
  app.insertBefore(box, anchor);
  const $x = id => document.getElementById(id);

  /* ---------- Helper ---------- */
  const EDU = ['SMA/SMK', 'Diploma', 'S1', 'S2 atau lebih'];
  const hex = h => { h = h.trim().replace('#', ''); return [0, 2, 4].map(i => parseInt(h.substr(i, 2), 16)); };
  const cssv = n => getComputedStyle(document.documentElement).getPropertyValue(n);
  const lum = c => (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255;
  const rbar = (x, y, w, h, r) => { r = Math.min(r, w / 2, h); return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`; };
  const quant = (s, p) => { const i = (s.length - 1) * p, lo = Math.floor(i), hi = Math.ceil(i); return s[lo] + (s[hi] - s[lo]) * (i - lo); };
  const groupsBy = (rows, key) => {
    if (key === 'usia') return AGE.map(a => [a[0], rows.filter(r => r.usia >= a[1] && r.usia <= a[2])]);
    const vals = [...new Set(ALL.map(r => r[key]))];
    if (key === 'edu') vals.sort((a, b) => ((EDU.indexOf(a) < 0 ? 99 : EDU.indexOf(a)) - (EDU.indexOf(b) < 0 ? 99 : EDU.indexOf(b))));
    else vals.sort();
    return vals.map(v => [v, rows.filter(r => r[key] === v)]);
  };
  const W = el => Math.max(260, el.clientWidth || 480);
  const empty = el => { el.innerHTML = '<p class="cap">Tidak ada data untuk filter ini.</p>'; };

  /* ---------- 1. Donut jenis kelamin ---------- */
  const GCOL = { 'Laki-laki': '--s1', 'Perempuan': '--s2', 'Tidak ingin menyebutkan': '--s3' };
  function donut(rows) {
    const el = $x('xDonut'), n = rows.length; if (!n) return empty(el);
    const cats = [...new Set(ALL.map(r => r.gender))].sort((a, b) => (Object.keys(GCOL).indexOf(a) + 100) % 100 - (Object.keys(GCOL).indexOf(b) + 100) % 100);
    const data = cats.map(c => [c, rows.filter(r => r.gender === c).length]).filter(d => d[1] > 0);
    const R = 70, C = 2 * Math.PI * R; let cum = 0, s = '<svg width="200" height="200" viewBox="0 0 200 200" role="img" aria-label="Donut komposisi jenis kelamin"><g transform="rotate(-90 100 100)">';
    data.forEach(([c, v], i) => {
      const len = v / n * C, gap = data.length > 1 ? 2 : 0;
      s += `<circle class="seg" data-i="${i}" cx="100" cy="100" r="${R}" fill="none" stroke="var(${GCOL[c] || '--tx2'})" stroke-width="30" stroke-dasharray="${Math.max(len - gap, 0)} ${C}" stroke-dashoffset="${-cum}"/>`;
      cum += len;
    });
    s += `</g><text x="100" y="98" text-anchor="middle" style="font-size:24px;font-weight:650;fill:var(--tx)">${nf0.format(n)}</text><text x="100" y="116" text-anchor="middle">responden</text></svg>`;
    const age = rows.map(r => r.usia).sort((a, b) => a - b);
    s += `<div><ul>${data.map(([c, v]) => `<li><i style="background:var(${GCOL[c] || '--tx2'})"></i>${esc(c)} <span>${nf0.format(v)} · ${nf.format(v / n * 100)}%</span></li>`).join('')}</ul>
      <p class="cap" style="margin:10px 0 0">Usia rata-rata ${nf.format(mean(rows, r => r.usia))} tahun · median ${nf.format(quant(age, .5))} · rentang ${age[0]}–${age[age.length - 1]}</p></div>`;
    el.className = 'donut'; el.innerHTML = s;
    el.querySelectorAll('circle.seg').forEach(c => {
      const [name, v] = data[+c.dataset.i];
      c.onmousemove = e => showTip(e, `<b>${esc(name)}</b>${nf0.format(v)} responden (${nf.format(v / n * 100)}%)`);
      c.onmouseleave = hideTip;
    });
  }

  /* ---------- 2. Perbandingan pendidikan ---------- */
  function edu(rows) {
    const g = groupsBy(rows, 'edu').filter(x => x[1].length);
    if (!g.length) { empty($x('xEdu')); $x('xEduT').innerHTML = ''; return; }
    xy($x('xEdu'), 'bar', g.map(x => x[0]), g.map(x => x[1].length), seriesFor(g));
    $x('xEduT').innerHTML = '<thead><tr><th>Pendidikan</th><th>n</th><th>Depresi</th><th>Cemas</th><th>Stres</th><th>Depresi sedang-berat/berat</th><th>Tidur (jam)</th></tr></thead><tbody>' +
      g.map(([l, rs]) => `<tr><td>${esc(l)}</td><td>${nf0.format(rs.length)}</td><td>${nf.format(mean(rs, r => r.d))}</td><td>${nf.format(mean(rs, r => r.a))}</td><td>${nf.format(mean(rs, r => r.s))}</td><td>${nf.format(rs.filter(r => ['Sedang-Berat', 'Berat'].includes(r.cD)).length / rs.length * 100)}%</td><td>${nf.format(mean(rs, r => r.tidur))}</td></tr>`).join('') + '</tbody>';
  }

  /* ---------- 3. Histogram ---------- */
  function hist(el, vals, w, max, col, title) {
    const nb = Math.floor(max / w) + 1, cnt = Array(nb).fill(0); vals.forEach(v => cnt[Math.min(nb - 1, Math.floor(v / w))]++);
    const Wd = W(el), H = 180, m = { l: 36, r: 6, t: 8, b: 24 }, iw = Wd - m.l - m.r, ih = H - m.t - m.b, mx = Math.max(...cnt, 1);
    const step = mx <= 10 ? 2 : mx <= 50 ? 10 : mx <= 100 ? 20 : mx <= 250 ? 50 : 100, top = Math.ceil(mx / step) * step;
    const y = v => m.t + ih - v / top * ih, bw = iw / nb;
    let s = `<h3>${title}</h3><svg width="${Wd}" height="${H}" viewBox="0 0 ${Wd} ${H}" role="img" aria-label="Histogram ${title}">`;
    for (let v = 0; v <= top; v += step) s += `<line x1="${m.l}" x2="${Wd - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${m.l - 5}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
    const every = nb > 10 ? 2 : 1;
    cnt.forEach((c, i) => {
      const lo = i * w, hi = Math.min(max, lo + w - 1);
      if (i % every === 0) s += `<text x="${m.l + bw * i + bw / 2}" y="${H - 8}" text-anchor="middle">${lo}</text>`;
      if (c) s += `<path d="${rbar(m.l + bw * i + 1, y(c), bw - 2, y(0) - y(c), 4)}" fill="var(${col})"/>`;
      s += `<rect class="hb" data-i="${i}" x="${m.l + bw * i}" y="${m.t}" width="${bw}" height="${ih}" fill="transparent"/>`;
    });
    el.innerHTML = s + '</svg>';
    el.querySelectorAll('.hb').forEach(r => {
      const i = +r.dataset.i, lo = i * w, hi = Math.min(max, lo + w - 1);
      r.onmousemove = e => showTip(e, `<b>Skor ${lo === hi ? lo : lo + '–' + hi}</b>${nf0.format(cnt[i])} responden (${nf.format(cnt[i] / vals.length * 100)}%)`);
      r.onmouseleave = hideTip;
    });
  }
  function hists(rows) {
    const el = $x('xHist'); if (!rows.length) return empty(el);
    if (!el.children.length) el.innerHTML = '<div></div><div></div><div></div>';
    const [a, b, c] = el.children;
    hist(a, rows.map(r => r.d), 3, 27, '--s1', 'Depresi (0–27)');
    hist(b, rows.map(r => r.a), 3, 21, '--s2', 'Kecemasan (0–21)');
    hist(c, rows.map(r => r.s), 4, 40, '--s3', 'Stres (0–40)');
  }

  /* ---------- 4. Boxplot ---------- */
  let bScale = 'd', bGroup = 'usia';
  const SC = { d: ['Depresi', 27, '--s1'], a: ['Kecemasan', 21, '--s2'], s: ['Stres', 40, '--s3'] };
  function boxplot(rows) {
    const el = $x('xBox'), [name, max, col] = SC[bScale], g = groupsBy(rows, bGroup).filter(x => x[1].length);
    if (!g.length) return empty(el);
    const Wd = W(el), H = 280, m = { l: 36, r: 8, t: 10, b: 28 }, iw = Wd - m.l - m.r, ih = H - m.t - m.b;
    const y = v => m.t + ih - v / max * ih, bw = iw / g.length, cx = i => m.l + bw * i + bw / 2, tk = max > 30 ? 10 : 5;
    let s = `<svg width="${Wd}" height="${H}" viewBox="0 0 ${Wd} ${H}" role="img" aria-label="Boxplot skor ${name}">`;
    for (let v = 0; v <= max; v += tk) s += `<line x1="${m.l}" x2="${Wd - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${m.l - 5}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
    const stats = g.map(([l, rs], i) => {
      const v = rs.map(r => r[bScale]).sort((a, b) => a - b), q1 = quant(v, .25), md = quant(v, .5), q3 = quant(v, .75), iqr = q3 - q1;
      const lo = v.find(x => x >= q1 - 1.5 * iqr), hi = [...v].reverse().find(x => x <= q3 + 1.5 * iqr), out = v.filter(x => x < lo || x > hi);
      const bx = Math.min(54, bw * .55), x0 = cx(i) - bx / 2;
      s += `<text x="${cx(i)}" y="${H - 9}" text-anchor="middle">${esc(l)}</text>
        <line x1="${cx(i)}" x2="${cx(i)}" y1="${y(hi)}" y2="${y(q3)}" stroke="var(${col})" stroke-width="2"/>
        <line x1="${cx(i)}" x2="${cx(i)}" y1="${y(q1)}" y2="${y(lo)}" stroke="var(${col})" stroke-width="2"/>
        <line x1="${cx(i) - bx / 4}" x2="${cx(i) + bx / 4}" y1="${y(hi)}" y2="${y(hi)}" stroke="var(${col})" stroke-width="2"/>
        <line x1="${cx(i) - bx / 4}" x2="${cx(i) + bx / 4}" y1="${y(lo)}" y2="${y(lo)}" stroke="var(${col})" stroke-width="2"/>
        <rect x="${x0}" y="${y(q3)}" width="${bx}" height="${Math.max(1, y(q1) - y(q3))}" rx="4" fill="var(${col})" fill-opacity=".28" stroke="var(${col})" stroke-width="2"/>
        <line x1="${x0}" x2="${x0 + bx}" y1="${y(md)}" y2="${y(md)}" stroke="var(${col})" stroke-width="4"/>`;
      [...new Set(out)].forEach(o => s += `<circle cx="${cx(i)}" cy="${y(o)}" r="4" fill="var(${col})" stroke="var(--surface)" stroke-width="2"/>`);
      return { l, n: v.length, min: v[0], q1, md, q3, max: v[v.length - 1], mean: mean(rs, r => r[bScale]), out: out.length };
    });
    stats.forEach((t, i) => s += `<rect class="bx" data-i="${i}" x="${m.l + bw * i}" y="${m.t}" width="${bw}" height="${ih + m.b}" fill="transparent"/>`);
    el.innerHTML = s + '</svg>';
    el.querySelectorAll('.bx').forEach(r => {
      const t = stats[+r.dataset.i];
      r.onmousemove = e => showTip(e, `<b>${esc(t.l)} · n=${nf0.format(t.n)}</b>Median ${nf.format(t.md)} · rata-rata ${nf.format(t.mean)}<br>Q1 ${nf.format(t.q1)} · Q3 ${nf.format(t.q3)}<br>Min ${t.min} · maks ${t.max}<br>Pencilan: ${t.out}`);
      r.onmouseleave = hideTip;
    });
  }
  const bindSeg = (id, fn) => document.querySelectorAll('#' + id + ' button').forEach(b => b.onclick = () => {
    document.querySelectorAll('#' + id + ' button').forEach(x => x.setAttribute('aria-pressed', x === b)); fn(b.dataset.k); boxplot(filtered());
  });
  bindSeg('xBoxScale', k => bScale = k); bindSeg('xBoxGroup', k => bGroup = k);

  /* ---------- 5. Korelasi ---------- */
  const VARS = [['Usia', 'Usia', 'usia'], ['Depresi', 'Depresi', 'd'], ['Kecemasan', 'Cemas', 'a'], ['Stres', 'Stres', 's'], ['Durasi tidur', 'Tidur', 'tidur'], ['Dukungan sosial', 'Dukungan', 'dukung']];
  function pearson(rows, a, b) {
    const n = rows.length; if (n < 3) return null;
    const ma = mean(rows, r => r[a]), mb = mean(rows, r => r[b]); let sab = 0, saa = 0, sbb = 0;
    rows.forEach(r => { const x = r[a] - ma, y = r[b] - mb; sab += x * y; saa += x * x; sbb += y * y; });
    return saa && sbb ? sab / Math.sqrt(saa * sbb) : null;
  }
  const strength = r => { const a = Math.abs(r); return (a < .1 ? 'hampir tidak ada hubungan' : a < .3 ? 'lemah' : a < .5 ? 'sedang' : 'kuat') + (a >= .1 ? (r > 0 ? ', searah' : ', berlawanan arah') : ''); };
  function corr(rows) {
    const el = $x('xCorr'); if (rows.length < 3) return empty(el);
    const neg = hex(cssv('--dv-neg')), pos = hex(cssv('--dv-pos')), mid = hex(cssv('--dv-mid'));
    let h = '<table class="hm"><thead><tr><th></th>' + VARS.map(v => `<th>${v[1]}</th>`).join('') + '</tr></thead><tbody>';
    VARS.forEach(([ln, , a]) => {
      h += `<tr><th class="r">${ln}</th>`;
      VARS.forEach(([cn, , b]) => {
        const r = a === b ? 1 : pearson(rows, a, b);
        if (r == null) { h += '<td>–</td>'; return; }
        const base = r >= 0 ? pos : neg, t = Math.abs(r), c = mid.map((x, k) => Math.round(x + (base[k] - x) * t));
        h += `<td style="background:rgb(${c});color:${lum(c) > .55 ? '#111' : '#fff'}" data-t="${esc(ln)} × ${esc(cn)}|${r}|${a === b ? 1 : 0}">${r.toFixed(2).replace('.', ',')}</td>`;
      });
      h += '</tr>';
    });
    el.innerHTML = h + '</tbody></table>';
    el.querySelectorAll('td[data-t]').forEach(td => {
      const [t, r, same] = td.dataset.t.split('|');
      td.onmousemove = e => showTip(e, `<b>${t}</b>r = ${(+r).toFixed(3).replace('.', ',')}${+same ? '' : '<br>' + strength(+r)}`);
      td.onmouseleave = hideTip;
    });
  }

  /* ---------- Render & sambungan ke filter/tema lama ---------- */
  function renderExtra(rows) { donut(rows); edu(rows); hists(rows); boxplot(rows); corr(rows); }
  let raf = 0;
  const run = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => { if (!ALL.length) return; try { renderExtra(filtered()); } catch (e) { console.error('extra-charts.js', e); } }); };
  // Dashboard lama memperbarui #count setiap kali render (filter, tema, ukuran layar, muat ulang data)
  new MutationObserver(run).observe($x('count'), { childList: true, characterData: true, subtree: true });
  run();
})();
