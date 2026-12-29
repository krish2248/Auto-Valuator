// All model work happens here, off the main thread: parsing the 4 MB model, predictions,
// the depreciation curve and the 128-coalition Shapley values.
import { createPredictor } from './predictor.js';
import { conditionEffect, marketChange, toToday } from './market.js';

const ready = fetch('model.json').then((r) => r.json()).then((M) => {
  const { q10, q50, q90, background, checks, ...meta } = M;
  void q10; void q50; void q90; void background; void checks;
  const P = createPredictor(M);
  const market = marketChange(P, M.catalogue);
  postMessage({ type: 'meta', meta: { ...meta, market } });
  return { M, P, market };
});

let latest = 0;
onmessage = async ({ data }) => {
  latest = data.id;
  const { M, P, market } = await ready;
  if (data.type === 'value') {
    const car = data.car;
    const today = (c) => toToday(P.predict(c), market);
    const kmYear = car.mileage / Math.max(M.listingYear - car.year, 0.5) || 15000;
    const curve = [];
    for (let y = 2011; y <= M.listingYear; y++) curve.push({ y, ...today({ ...car, year: y, mileage: Math.round(kmYear * Math.max(M.listingYear - y, 0.5)) }) });
    const clean = today(car);
    const condition = conditionEffect(clean.likely, data.condition);
    const price = Object.fromEntries(Object.entries(clean).map(([k, v]) => [k, v * condition.factor]));
    postMessage({ type: 'value', id: data.id, price, clean, curve });
    // The explanation takes a second or so: only work it out for the last change, so fast clicks don't pile up.
    setTimeout(() => {
      if (latest === data.id) postMessage({ type: 'shapley', id: data.id, ...P.shapley(car), marketEuros: clean.likely - clean.likely / market.factor, damage: condition.parts });
    }, 80);
  }
};
