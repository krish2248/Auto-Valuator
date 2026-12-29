// Turns the model's 2021 price into a price for today, then takes off visible damage.
// Pure functions, no DOM: tested in tests/market.test.mjs.

// The training data is from 2021. These are averages of German asking prices seen in 2026 (AutoUncle model pages),
// next to what the model says for the same first-registration year and mileage.
export const BENCHMARKS = [
  { make: 'Honda', model: 'Jazz', year: 2015, km: 100800, now: 9466 },
  { make: 'Volkswagen', model: 'Golf', year: 2016, km: 125400, now: 13100 },
  { make: 'Opel', model: 'Corsa', year: 2015, km: 115000, now: 6460 },
  { make: 'Ford', model: 'Fiesta', year: 2014, km: 125300, now: 5454 },
  { make: 'Toyota', model: 'Yaris', year: 2018, km: 69000, now: 12700 },
  { make: 'BMW', model: '320', year: 2016, km: 187200, now: 13400 },
];
export const MARKET_YEAR = 2026;

/** Average market change since 2021 (geometric mean) and how much it differs between cars (log sd). */
export function marketChange(predictor, catalogue) {
  const logs = BENCHMARKS.map((b) => {
    const { hp, fuel, gear } = catalogue[b.make].models[b.model];
    return Math.log(b.now / predictor.likely({ make: b.make, model: b.model, year: b.year, mileage: b.km, hp, fuel, gear, offer: 'Used' }));
  });
  const mean = logs.reduce((a, b) => a + b, 0) / logs.length;
  const sd = Math.sqrt(logs.reduce((a, b) => a + (b - mean) ** 2, 0) / (logs.length - 1));
  return { factor: Math.exp(mean), sd };
}

/** 2021 range → today's range. The range gets wider, because the market change differs from car to car. */
export function toToday(p, { factor, sd }) {
  const extra = 1.2816 * sd; // 80 % of a normal distribution
  const likely = p.likely * factor;
  const side = (edge) => Math.exp(Math.hypot(Math.log(edge / p.likely), extra));
  return { low: likely / side(p.low), likely, high: likely * side(p.high) };
}

// cost: typical repair bill in euros. share: part of the price. The first option is what an average listing looks like.
export const CONDITION = {
  scratches: { label: 'Scratches', options: [
    { id: 'none', label: 'None or tiny' },
    { id: 'few', label: 'A few light', cost: 150 },
    { id: 'many', label: 'Several panels', cost: 500 },
    { id: 'deep', label: 'Deep, to metal', cost: 1100 },
  ] },
  dents: { label: 'Dents', options: [
    { id: 'none', label: 'None' },
    { id: 'small', label: '1–2 parking dents', cost: 200 },
    { id: 'medium', label: 'Several', cost: 550 },
    { id: 'large', label: 'Large, bent panel', cost: 1200 },
  ] },
  windscreen: { label: 'Windscreen', options: [
    { id: 'clear', label: 'Clear' },
    { id: 'chip', label: 'Stone chip', cost: 100 },
    { id: 'crack', label: 'Cracked', cost: 1000 },
  ] },
  wear: { label: 'Wear and tear', options: [
    { id: 'normal', label: 'Normal for its age' },
    { id: 'low', label: 'Like new', share: 0.05 },
    { id: 'worn', label: 'Worn', share: -0.07 },
    { id: 'heavy', label: 'Very worn', share: -0.15 },
  ] },
};
export const MAX_LOSS = 0.45; // cosmetic damage never takes more than this off the price

/** choice: { scratches: 'few', … } → { factor, parts: [{ key, label, euros }] } for a car worth `price`. */
export function conditionEffect(price, choice) {
  const parts = [];
  for (const [key, group] of Object.entries(CONDITION)) {
    const o = group.options.find((x) => x.id === choice[key]);
    const euros = o ? (o.share ?? 0) * price - (o.cost ?? 0) : 0;
    if (euros) parts.push({ key, label: `${group.label}: ${o.label.toLowerCase()}`, euros });
  }
  const total = parts.reduce((a, p) => a + p.euros, 0);
  const floor = -MAX_LOSS * price;
  if (total < floor) for (const p of parts) p.euros *= floor / total;
  return { factor: 1 + Math.max(total, floor) / price, parts };
}

/** "150,000", "1,50,000", "150.000 km" → 150000 */
export function parseKm(text) {
  const digits = String(text).replace(/\D/g, '');
  return digits ? Math.min(300000, Number(digits)) : null;
}
