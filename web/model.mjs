export const LIMIT = 300;
export function features(time, lags) {
  if (typeof time !== 'string' || !/^\d{4}-\d\d-\d\dT\d\d:00$/.test(time))
    throw new Error('Choose a date and a whole hour, such as 17:00.');
  const d = new Date(time + ':00Z');
  if (!Number.isFinite(+d) || d.toISOString().slice(0,16) !== time || !/^(2011|2012)-/.test(time))
    throw new Error('Enter a valid date in 2011 or 2012 for this historical model.');
  if (!Array.isArray(lags) || lags.length !== 3 || !lags.every(n=>Number.isInteger(n)&&n>=0&&n<=1000))
    throw new Error('Enter all three rental counts as whole numbers from 0 to 1,000.');
  const m = d.getUTCMonth() * 2 * Math.PI / 12;
  return [d.getUTCHours(), +(d.getUTCDay()===0||d.getUTCDay()===6), Math.sin(m), Math.cos(m), ...lags];
}
export function probability(model, time, lags) {
  const x = features(time, lags).map(Math.fround);
  let s=model.bias;
  for (const nodes of model.trees) {
    let i=0;
    while(nodes[i][0]>=0) {
      const [f, split, left,right] = nodes[i];
      i = x[f] <= split ? left : right;
    }
    s += model.rate * nodes[i][4];
  }
  return 1/(1+Math.exp(-(model.scale*s+model.offset)));
}
export function decision(p, coverage, miss) {
  if (![coverage,miss].every(x=>Number.isInteger(x)&&x>=1&&x<=1000)) throw new Error('Enter costs as whole numbers from 1 to 1,000.');
  const threshold=coverage/miss;
  return {threshold, alert:p>=threshold && threshold<1, noActionCost:p*miss, coverage};
}
export function evaluate(rows, source, coverage, miss) {
  const out={alerts:0, detected:0, falseAlarms:0, missed:0, cost:0};
  for (const row of rows) {
    const alert = source==='never' ? false : source==='always' ? true : decision(row[source],coverage,miss).alert;
    const peak=row[4]>=LIMIT;
    if (alert) { out.alerts++; out.cost+=coverage; if(peak) out.detected++; else out.falseAlarms++; }
    else if (peak) { out.missed++; out.cost+=miss; }
  }
  return out;
}

