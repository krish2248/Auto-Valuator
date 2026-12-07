// All model work happens here, off the main thread: parsing the 4 MB model, predictions,
// the depreciation curve and the 128-coalition Shapley values.
import { createPredictor } from './predictor.js';

const ready = fetch('model.json').then((r) => r.json()).then((M) => {
  const { q10, q50, q90, background, checks, ...meta } = M;
  void q10; void q50; void q90; void background; void checks;
  postMessage({ type: 'meta', meta });
  return { M, P: createPredictor(M) };
});

onmessage = async ({ data }) => {
  const { M, P } = await ready;
  if (data.type === 'value') {
    const car = data.car;
    const kmYear = car.mileage / Math.max(M.listingYear - car.year, 0.5) || 15000;
    const curve = [];
    for (let y = 2011; y <= M.listingYear; y++) curve.push({ y, ...P.predict({ ...car, year: y, mileage: Math.round(kmYear * Math.max(M.listingYear - y, 0.5)) }) });
    postMessage({ type: 'value', id: data.id, price: P.predict(car), curve });
    postMessage({ type: 'shapley', id: data.id, ...P.shapley(car) });
  }
};
