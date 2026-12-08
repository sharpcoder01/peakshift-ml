import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {features,probability,decision,evaluate} from '../web/model.mjs';
const load=name=>JSON.parse(readFileSync(new URL('../web/assets/'+name+'.json',import.meta.url)));
const model=load('model'), metrics=load('metrics'), rows=load('holdout');
test('export matches sklearn across the entire out-of-time holdout',()=>{
  for(const row of rows) assert.ok(Math.abs(probability(model,row[0],row.slice(1,4))-row[5])<5.1e-10,row[0]);
});
test('invalid dates, missing counts and non-hour timestamps are rejected',()=>{
  for(const t of ['2012-02-30T00:00','2012-01-01T00:30','2026-01-01T00:00','2012-03-08T24:00']) assert.throws(()=>features(t,[1,2,3]));
  for(const l of [[0,NaN,0],[0,0],[1001,5,2],[0,9,2.5]]) assert.throws(()=>features('2012-01-01T00:00',l));
  assert.deepEqual(features('2012-02-29T17:00',[1,2,3]).slice(0,2),[17,0]);
});
test('cost rule handles ties, expensive coverage and malformed costs',()=>{
  assert.equal(decision(.29,30,100).alert,false);
  assert.equal(decision(.30,30,100).alert,true);
  assert.equal(decision(.99,100,100).alert,false);
  assert.throws(()=>decision(.2,0,100));
});
test('folds are disjoint, chronological, and holdout totals match',()=>{
  assert.ok(metrics.splits[0].last<metrics.splits[1].first);
  assert.ok(metrics.splits[1].last<metrics.splits[2].first);
  assert.equal(metrics.n,rows.length);
  assert.equal(metrics.positives,rows.filter(r=>r[4]>=300).length);
  assert.equal(new Set(rows.map(r=>r[0])).size,rows.length);
});
test('policy counts and realized cost are internally consistent',()=>{
  for(const s of [5,6,7,'never','always']) {
    const x=evaluate(rows,s,30,100);
    assert.equal(x.detected+x.falseAlarms,x.alerts);
    assert.equal(x.detected+x.missed,metrics.positives);
    assert.equal(x.cost,x.alerts*30+x.missed*100);
  }
  assert.equal(evaluate(rows,'always',30,100).cost,rows.length*30);
  assert.equal(evaluate(rows,'never',30,100).cost,metrics.positives*100);
});
test('holdout Brier values recompute from data without leakage from evaluation output',()=>{
  for(const [k,i] of [['model',5],['logistic',6],['calendar',7]]) {
    assert.ok(Math.abs(rows.reduce((sum,r)=>sum+(r[i]-Number(r[4]>=300))**2,0)/rows.length-metrics[k].brier)<1e-9);
  }
});
