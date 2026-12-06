// The browser predictor must reproduce the Python model exactly (cases exported by autoval.export).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createPredictor } from '../web/predictor.js';

const M = JSON.parse(readFileSync(new URL('../web/model.json', import.meta.url)));
const P = createPredictor(M);
const close = (a, b, rel = 1e-5) => Math.abs(a - b) <= rel * Math.max(1, Math.abs(b));

test('price range matches Python for every exported case', () => {
  for (const c of M.checks) {
    const p = P.predict(c.car);
    assert.ok(close(p.likely, c.likely), `likely ${p.likely} vs ${c.likely}`);
    assert.ok(close(p.low, c.low) && close(p.high, c.high), 'range');
  }
});

test('Shapley values match Python and add up to the prediction', () => {
  for (const c of M.checks) {
    const { base, phi } = P.shapley(c.car);
    assert.ok(close(base, c.base), 'base');
    for (const k of Object.keys(c.phi)) assert.ok(Math.abs(phi[k] - c.phi[k]) < 0.01, `${k}: ${phi[k]} vs ${c.phi[k]}`);
    const sum = base + Object.values(phi).reduce((a, b) => a + b, 0);
    assert.ok(close(sum, P.predict(c.car).likely), 'additivity');
  }
});
