import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createPredictor } from '../web/predictor.js';
import { BENCHMARKS, CONDITION, MAX_LOSS, conditionEffect, marketChange, parseKm, toToday } from '../web/market.js';

const M = JSON.parse(readFileSync(new URL('../web/model.json', import.meta.url)));
const P = createPredictor(M);
const market = marketChange(P, M.catalogue);
const car = (b) => ({ make: b.make, model: b.model, year: b.year, mileage: b.km, offer: 'Used', ...M.catalogue[b.make].models[b.model] });

test('every 2026 benchmark average falls inside today\'s range', () => {
  for (const b of BENCHMARKS) {
    const p = toToday(P.predict(car(b)), market);
    assert.ok(p.low < b.now && b.now < p.high, `${b.make} ${b.model}: ${b.now} not in ${p.low}–${p.high}`);
  }
});

test('Honda Jazz 2015, petrol, manual, 150,000 km: €9,000 is inside the range', () => {
  const p = toToday(P.predict(car({ make: 'Honda', model: 'Jazz', year: 2015, km: 150000 })), market);
  assert.ok(p.likely > 7000 && p.likely < 9000, String(p.likely));
  assert.ok(p.low < 9000 && p.high > 9000, `${p.low}–${p.high}`);
});

test('today\'s range is wider than the 2021 range', () => {
  const a = { low: 8000, likely: 10000, high: 12000 };
  const b = toToday(a, { factor: 1.1, sd: 0.1 });
  assert.ok(Math.abs(b.likely - 11000) < 1e-6);
  assert.ok(b.high / b.low > a.high / a.low);
});

test('no damage changes nothing; each damage lowers the price', () => {
  assert.equal(conditionEffect(9000, {}).factor, 1);
  for (const [key, group] of Object.entries(CONDITION))
    for (const o of group.options.slice(1)) {
      const { factor } = conditionEffect(9000, { [key]: o.id });
      assert.ok(o.id === 'low' ? factor > 1 : factor < 1, `${key} ${o.id}`);
    }
});

test('damage on a cheap car is capped and the parts still add up', () => {
  const { factor, parts } = conditionEffect(2000, { scratches: 'deep', dents: 'large', windscreen: 'crack', wear: 'heavy' });
  assert.ok(Math.abs(factor - (1 - MAX_LOSS)) < 1e-9);
  assert.ok(Math.abs(parts.reduce((a, p) => a + p.euros, 0) + MAX_LOSS * 2000) < 1e-6);
});

test('mileage can be typed in any format', () => {
  for (const s of ['150000', '150,000', '1,50,000', '150.000 km']) assert.equal(parseKm(s), 150000);
  assert.equal(parseKm(''), null);
});
