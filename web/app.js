import { CONDITION, MARKET_YEAR, parseKm } from './market.js';

const $ = (s) => document.querySelector(s);
const euro = (v) => `€${(Math.round(v / 100) * 100).toLocaleString('en-GB')}`;
const signed = (v) => `${v >= 0 ? '+' : '−'}${euro(Math.abs(v))}`;
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

// The model lives in a Web Worker (worker.js); this thread only renders.
document.body.classList.add('loading');
const worker = new Worker('worker.js', { type: 'module' });
let reqId = 0;
const M = await new Promise((resolve) => {
  worker.addEventListener('message', function onMeta({ data }) {
    if (data.type === 'meta') {
      worker.removeEventListener('message', onMeta);
      resolve(data.meta);
    }
  });
});
document.body.classList.remove('loading');

// ---------------------------------------------------------------- form
const cat = M.catalogue;
const makes = Object.keys(cat).sort((a, b) => (a === 'Other') - (b === 'Other') || a.localeCompare(b));
const opt = (v, label = v) => `<option value="${v.replace(/"/g, '&quot;')}">${label}</option>`;
$('#make').innerHTML = makes.map((m) => opt(m, `${m} (${cat[m].n.toLocaleString('en-GB')})`)).join('');
const years = [];
for (let y = M.listingYear; y >= 2011; y--) years.push(y);
$('#year').innerHTML = years.map((y) => opt(String(y))).join('');
$('#offer').innerHTML = M.categories.offer.map((o) => opt(o)).join('');
const seg = (el, values) => {
  el.innerHTML = values.map((v) => `<button type="button" aria-pressed="false" data-v="${v}">${v}</button>`).join('');
  el.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    setSeg(el, b.dataset.v);
    update();
  });
};
const setSeg = (el, v) => el.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === v)));
const segValue = (el) => el.querySelector('[aria-pressed="true"]')?.dataset.v;
seg($('#fuel'), M.categories.fuel);
seg($('#gear'), M.categories.gear);
$('#condition').innerHTML = Object.entries(CONDITION).map(([key, g]) => `<fieldset><legend>${g.label}</legend><div class="seg" id="c-${key}"></div></fieldset>`).join('');
for (const [key, g] of Object.entries(CONDITION)) {
  const el = $(`#c-${key}`);
  seg(el, g.options.map((o) => o.id));
  el.querySelectorAll('button').forEach((b, i) => (b.textContent = g.options[i].label));
  setSeg(el, g.options[0].id);
}
const readCondition = () => Object.fromEntries(Object.keys(CONDITION).map((k) => [k, segValue($(`#c-${k}`))]));

const modelName = (make, m) => (m.endsWith('(other)') ? `Other ${make === 'Other' ? 'makes' : `${make} models`}` : m);
const carName = (c) => (c.model.endsWith('(other)') ? modelName(c.make, c.model) : `${c.make} ${c.model}`);
function fillModels(make, keep) {
  const models = Object.entries(cat[make].models).sort((a, b) => a[0].endsWith('(other)') - b[0].endsWith('(other)') || b[1].n - a[1].n);
  $('#model').innerHTML = models.map(([m, info]) => opt(m, `${modelName(make, m)} (${info.n})`)).join('');
  if (keep && cat[make].models[keep]) $('#model').value = keep;
  applyModelDefaults();
}
function applyModelDefaults() {
  const info = cat[$('#make').value].models[$('#model').value];
  $('#hp').value = info.hp;
  setSeg($('#fuel'), info.fuel);
  setSeg($('#gear'), info.gear);
}

function readCar() {
  return {
    make: $('#make').value,
    model: $('#model').value,
    year: Number($('#year').value),
    mileage: Number($('#mileage').value),
    hp: Math.min(700, Math.max(40, Number($('#hp').value) || 100)),
    fuel: segValue($('#fuel')),
    gear: segValue($('#gear')),
    offer: $('#offer').value,
  };
}

// ---------------------------------------------------------------- gauge
const G = { cx: 160, cy: 160, r: 120 };
const polar = (t, r = G.r) => {
  const a = Math.PI * (1 - t);
  return [G.cx + r * Math.cos(a), G.cy - r * Math.sin(a)];
};
const arc = (t0, t1) => {
  const [x0, y0] = polar(t0);
  const [x1, y1] = polar(t1);
  return `M${x0.toFixed(1)} ${y0.toFixed(1)} A${G.r} ${G.r} 0 0 1 ${x1.toFixed(1)} ${y1.toFixed(1)}`;
};
function niceMax(v) {
  const step = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * step >= v) return m * step;
  return 10 * step;
}
let lastAngle = -90;
function drawGauge(p) {
  const max = niceMax(p.high * 1.25);
  const t = (v) => Math.min(1, Math.max(0, v / max));
  const ticks = [0, 0.25, 0.5, 0.75, 1]
    .map((f) => {
      const [x0, y0] = polar(f, G.r - 16);
      const [x1, y1] = polar(f, G.r - 26);
      const [lx, ly] = polar(f, G.r - 42);
      const label = f * max >= 1000 ? `${Math.round((f * max) / 1000)}k` : String(f * max);
      return `<line class="gauge-tick" x1="${x0}" y1="${y0}" x2="${x1}" y2="${y1}"/><text class="gauge-lab" x="${lx}" y="${ly + 4}" text-anchor="middle">€${label}</text>`;
    })
    .join('');
  const angle = -90 + 180 * t(p.likely);
  $('#gauge').innerHTML = `<title id="g-title">Price gauge: fair range ${euro(p.low)} to ${euro(p.high)}, most likely ${euro(p.likely)}</title>
    <path class="gauge-track" d="${arc(0, 1)}"/><path class="gauge-band" d="${arc(t(p.low), Math.max(t(p.high), t(p.low) + 0.005))}"/>${ticks}
    <line class="needle" x1="160" y1="160" x2="160" y2="92" style="transform:rotate(${reduced ? angle : lastAngle}deg)"/><circle class="hub" cx="160" cy="160" r="9"/>`;
  const needle = $('#gauge .needle');
  if (!reduced) requestAnimationFrame(() => requestAnimationFrame(() => (needle.style.transform = `rotate(${angle}deg)`)));
  lastAngle = angle;
}

function countUp(el, to) {
  const from = Number(el.dataset.v || 0);
  el.dataset.v = String(to);
  if (reduced || !from) return void (el.textContent = euro(to));
  const t0 = performance.now();
  const step = (now) => {
    const k = Math.min(1, (now - t0) / 500);
    el.textContent = euro(from + (to - from) * (1 - (1 - k) ** 3));
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ---------------------------------------------------------------- fairness
let current = null;
function verdict() {
  const ask = Number($('#ask').value);
  const mark = $('#ask-mark');
  const v = $('#verdict');
  if (!current || !ask) {
    mark.hidden = true;
    v.textContent = 'Enter the asking price from a listing to see where it sits.';
    v.className = 'verdict';
    return;
  }
  const { low, likely, high } = current;
  // zone boundaries map to 25 % steps: low → 25 %, likely → 50 %, high → 75 %
  const pos = ask < low ? 25 * Math.max(0, ask / low) : ask < likely ? 25 + (25 * (ask - low)) / (likely - low || 1) : ask < high ? 50 + (25 * (ask - likely)) / (high - likely || 1) : Math.min(100, 75 + 25 * ((ask - high) / high) * 2);
  mark.hidden = false;
  mark.style.left = `${pos}%`;
  const [cls, text] =
    ask < low ? ['bargain', `Below the range (${euro(low - ask)} under). A bargain — or a sign of damage, high mileage not stated, or a scam. Check the history.`]
    : ask <= likely ? ['good', `Good price: between the bottom of the range and the most likely price.`]
    : ask <= high ? ['fair', `Fair, on the high side: above the most likely price but inside the range. Room to negotiate ${euro(ask - likely)}.`]
    : ['expensive', `Expensive: ${euro(ask - high)} above the top of the range. Unless it has rare equipment or a full history, negotiate or keep looking.`];
  v.className = `verdict ${cls}`;
  v.textContent = text;
}

// ---------------------------------------------------------------- explanation
const LABEL = {
  car: (c) => carName(c),
  year: (c) => `First registered ${c.year}`,
  mileage: (c) => `${c.mileage.toLocaleString('en-GB')} km`,
  power: (c) => `${c.hp} hp`,
  fuel: (c) => c.fuel,
  gearbox: (c) => `${c.gear} gearbox`,
  'offer type': (c) => `Offer: ${c.offer}`,
};
function explain(car, base, phi, marketEuros, damage) {
  const label = (k) => LABEL[k]?.(car) ?? k;
  const rows = [...Object.entries(phi), [`Prices ${M.listingYear} → ${MARKET_YEAR}`, marketEuros], ...damage.map((d) => [d.label, d.euros])].sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const max = Math.max(...rows.map(([, v]) => Math.abs(v)), 1);
  $('#why-base').textContent = `Start: ${euro(base)}, the average price the model gives 40 random listings. Each line then moves the price up or down; together they add up to the most likely price.`;
  $('#waterfall').innerHTML = rows
    .map(([k, v]) => {
      const w = ((Math.abs(v) / max) * 50).toFixed(1);
      const style = v >= 0 ? `left:50%;width:${w}%` : `right:50%;width:${w}%`;
      return `<div class="wf"><span>${label(k)}</span><div class="bar"><i class="${v >= 0 ? 'up' : 'down'}" style="${style}"></i></div><span class="v">${signed(v)}</span></div>`;
    })
    .join('');
  const plus = rows.filter(([, v]) => v > 150).slice(0, 2);
  const minus = rows.filter(([, v]) => v < -150).slice(0, 2);
  const words = (list) => list.map(([k, v]) => `${k === 'car' ? label(k) : label(k).replace(/^[A-Z][a-z]/, (w) => w.toLowerCase())} (${signed(v)})`).join(' and ');
  $('#why').textContent = [plus.length ? `Raising the price: ${words(plus)}.` : '', minus.length ? `Lowering it: ${words(minus)}.` : ''].join(' ');
}

// ---------------------------------------------------------------- depreciation
function depreciation(car, pts) {
  $('#dep-title').textContent = carName(car);
  const W = 520, H = 260, L = 56, R = 14, T = 14, B = 34;
  const ymax = niceMax(Math.max(...pts.map((p) => p.high)) * 1.05);
  const X = (y) => L + ((y - 2011) / (M.listingYear - 2011)) * (W - L - R);
  const Y = (v) => H - B - (v / ymax) * (H - T - B);
  const grid = [0, 0.25, 0.5, 0.75, 1].map((f) => `<line class="axis" x1="${L}" x2="${W - R}" y1="${Y(f * ymax)}" y2="${Y(f * ymax)}"/><text class="axis-lab" x="${L - 8}" y="${Y(f * ymax) + 4}" text-anchor="end">€${Math.round((f * ymax) / 1000)}k</text>`).join('');
  const xl = pts.filter((p) => (p.y - 2011) % 2 === 0).map((p) => `<text class="axis-lab" x="${X(p.y)}" y="${H - 12}" text-anchor="middle">${p.y}</text>`).join('');
  const band = `M${pts.map((p) => `${X(p.y)},${Y(p.high)}`).join('L')}L${pts.slice().reverse().map((p) => `${X(p.y)},${Y(p.low)}`).join('L')}Z`;
  const line = `M${pts.map((p) => `${X(p.y)},${Y(p.likely)}`).join('L')}`;
  const me = pts.find((p) => p.y === car.year);
  $('#dep').innerHTML = `<title id="dep-t">Most likely price by first-registration year: ${carName(car)}</title>${grid}${xl}<path class="dep-band" d="${band}"/><path class="dep-line" d="${line}"/><circle class="dep-you" cx="${X(me.y)}" cy="${Y(me.likely)}" r="7"><title>Your car: ${euro(me.likely)}</title></circle>`;
}

// ---------------------------------------------------------------- update
let lastCar = null;
function update() {
  const car = readCar();
  lastCar = car;
  if (document.activeElement !== $('#km')) $('#km').value = car.mileage.toLocaleString('en-GB');
  const condition = readCondition();
  worker.postMessage({ type: 'value', id: ++reqId, car, condition });
  const q = new URLSearchParams(Object.entries({ ...car, ...condition }).map(([k, v]) => [k, String(v)]));
  history.replaceState(null, '', `?${q}`);
}
worker.addEventListener('message', ({ data }) => {
  if (data.id !== reqId) return; // a newer request is on its way
  if (data.type === 'value') {
    current = data.price;
    drawGauge(current);
    countUp($('#low'), current.low);
    countUp($('#high'), current.high);
    countUp($('#likely'), current.likely);
    const off = data.clean.likely - data.price.likely;
    $('#condition-note').textContent = Math.abs(off) < 50 ? '' : off > 0 ? `${euro(off)} less than the same car without this damage (${euro(data.clean.likely)}).` : `${euro(-off)} more than the same car in normal condition (${euro(data.clean.likely)}).`;
    verdict();
    depreciation(lastCar, data.curve);
  } else if (data.type === 'shapley') explain(lastCar, data.base, data.phi, data.marketEuros, data.damage);
});

$('#make').addEventListener('change', () => { fillModels($('#make').value); update(); });
$('#model').addEventListener('change', () => { applyModelDefaults(); update(); });
for (const id of ['#year', '#offer', '#hp']) $(id).addEventListener('change', update);
$('#mileage').addEventListener('input', update);
$('#km').addEventListener('input', () => {
  const km = parseKm($('#km').value);
  if (km !== null) { $('#mileage').value = km; update(); }
});
$('#km').addEventListener('blur', () => ($('#km').value = Number($('#mileage').value).toLocaleString('en-GB')));
$('#ask').addEventListener('input', verdict);

// ---------------------------------------------------------------- about + guides
const fmtInt = (n) => n.toLocaleString('en-GB');
$('#n-rows').textContent = fmtInt(M.metrics.data.rows);
$('#m-rows').textContent = fmtInt(M.metrics.data.rows);
$('#m-models').textContent = fmtInt(M.metrics.data.models);
$('#m-factor').textContent = `${((M.market.factor - 1) * 100).toFixed(0)} % more`;
const iv = M.metrics.interval;
$('#interval-note').textContent = `Asking price in ${MARKET_YEAR}: the ${M.listingYear} model price × ${M.market.factor.toFixed(2)}. On ${fmtInt(M.metrics.data.test)} test listings the ${M.listingYear} range was right ${(iv.coverage_conformal * 100).toFixed(0)} % of the time; today’s range is wider because the market change differs by car.`;
const rowsT = [...Object.entries(M.metrics.test).map(([n, m]) => [n.replace(' (deployed)', ''), m, '']), ['This site: p10/p50/p90, fitted on 85 % of training data', M.metrics.deployed, 'deployed']]
  .map(([name, m, cls]) => `<tr class="${cls}"><td>${name}</td><td>€${fmtInt(Math.round(m.mae))}</td><td>€${fmtInt(Math.round(m.median_ae))}</td><td>${m.mape.toFixed(1)} %</td><td>${m.r2.toFixed(3)}</td></tr>`)
  .join('');
$('#metrics').insertAdjacentHTML('beforeend', `<thead><tr><th>Model</th><th>MAE</th><th>Median error</th><th>MAPE</th><th>R²</th></tr></thead><tbody>${rowsT}</tbody>`);
const popular = Object.entries(cat)
  .flatMap(([make, v]) => Object.entries(v.models).map(([model, info]) => ({ make, model, n: info.n })))
  .filter((m) => !m.model.endsWith('(other)'))
  .sort((a, b) => b.n - a.n)
  .slice(0, 24);
const slug = (s) => s.toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
$('#guides').innerHTML = popular.map((m) => `<a href="cars/${slug(`${m.make} ${m.model}`)}/">${m.make} ${m.model}</a>`).join('');

// ---------------------------------------------------------------- start (from URL or a popular default)
const q = new URLSearchParams(location.search);
const startMake = q.get('make') && cat[q.get('make')] ? q.get('make') : 'Volkswagen';
$('#make').value = startMake;
fillModels(startMake, q.get('model') || 'Golf');
if (q.get('year')) $('#year').value = q.get('year');
else $('#year').value = '2016';
$('#mileage').value = q.get('mileage') || '90000';
if (q.get('hp')) $('#hp').value = q.get('hp');
if (q.get('fuel')) setSeg($('#fuel'), q.get('fuel'));
if (q.get('gear')) setSeg($('#gear'), q.get('gear'));
for (const [k, g] of Object.entries(CONDITION)) if (g.options.some((o) => o.id === q.get(k))) setSeg($(`#c-${k}`), q.get(k));
if (q.get('offer')) $('#offer').value = q.get('offer');
else $('#offer').value = 'Used';
update();
