// Evaluates the exported LightGBM trees in the browser (identical to Python; see tests/predictor.test.mjs)
// and computes exact interventional Shapley values of the 7 inputs, in euros.
export function createPredictor(M) {
  const catIndex = Object.fromEntries(M.categorical.map((c) => [c, new Map(M.categories[c].map((v, i) => [v, i]))]));
  const cache = new WeakMap();
  const setOf = (arr) => {
    let s = cache.get(arr);
    if (!s) cache.set(arr, (s = new Set(arr)));
    return s;
  };

  function features(car) {
    const age = Math.max(0, M.listingYear - car.year);
    const row = { ...car, age, km_per_year: car.mileage / Math.max(age, 0.5), kw: car.hp * 0.7355 };
    return M.features.map((f) => {
      if (catIndex[f]) {
        const code = catIndex[f].get(row[f]);
        return code === undefined ? -1 : code;
      }
      return row[f];
    });
  }

  function evalTrees(trees, x) {
    let sum = 0;
    for (const t of trees) {
      let n = t;
      while (typeof n !== 'number') {
        const v = x[n[0]];
        const thr = n[1];
        const left = Array.isArray(thr) ? v >= 0 && setOf(thr).has(v) : v <= thr;
        n = left ? n[2] : n[3];
      }
      sum += n;
    }
    return sum;
  }

  function predict(car) {
    const x = features(car);
    const mid = evalTrees(M.q50, x);
    const lo = Math.min(evalTrees(M.q10, x) - M.conformal, mid);
    const hi = Math.max(evalTrees(M.q90, x) + M.conformal, mid);
    return { low: Math.exp(lo), likely: Math.exp(mid), high: Math.exp(hi) };
  }

  const likely = (car) => Math.exp(evalTrees(M.q50, features(car)));

  function shapley(car) {
    const names = Object.keys(M.players);
    const n = names.length;
    const v = new Float64Array(1 << n);
    for (let mask = 0; mask < 1 << n; mask++) {
      let s = 0;
      for (const b of M.background) {
        const row = { ...b };
        names.forEach((p, i) => {
          if (mask & (1 << i)) for (const col of M.players[p]) row[col] = car[col];
        });
        s += likely(row);
      }
      v[mask] = s / M.background.length;
    }
    const fact = [1];
    for (let i = 1; i <= n; i++) fact[i] = fact[i - 1] * i;
    const bits = (m) => { let c = 0; while (m) { c += m & 1; m >>= 1; } return c; };
    const phi = {};
    names.forEach((p, i) => {
      let total = 0;
      for (let mask = 0; mask < 1 << n; mask++) {
        if (mask & (1 << i)) continue;
        const k = bits(mask);
        total += (fact[k] * fact[n - k - 1] / fact[n]) * (v[mask | (1 << i)] - v[mask]);
      }
      phi[p] = total;
    });
    return { base: v[0], phi };
  }

  return { predict, likely, shapley, features };
}
