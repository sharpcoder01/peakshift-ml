import {probability,decision,evaluate,LIMIT} from './model.mjs';
const $=id=>document.getElementById(id);
const fields=['time','lag1','lag24','lag168'];
const pct=x=>new Intl.NumberFormat('en',{style:'percent',maximumFractionDigits:1}).format(x);
const num=x=>new Intl.NumberFormat('en',{maximumFractionDigits:2}).format(x);
const cell=x=>`<td>${x}</td>`;
let model,metrics,rows,choices,last;
const labels=[['Calibrated trees',5],['Logistic baseline',6],['Calendar baseline',7],['Never cover','never'],['Always cover','always']];
function tile(value,label,small) {return `<div class="tile"><b>${value}</b>${label}<small>${small}</small></div>`;}
function renderEvidence(){
  $('cards').innerHTML=tile(metrics.model.brier.toFixed(4),'Model Brier score','Lower is better')
    +tile(metrics.logistic.brier.toFixed(4),'Logistic baseline','Brier score')+tile(num(metrics.n),'Holdout predictions',num(metrics.positives)+' observed peaks');
  $('splits').innerHTML=metrics.splits.map(s=>tile(num(s.rows),s.name,s.first.slice(0,10)+' to '+s.last.slice(0,10))).join('');
  const modelRows=[['Calibrated trees','model'],['Uncalibrated trees','uncalibrated'],['Logistic baseline','logistic'],['Calendar baseline','calendar']];
  $('model-scores').innerHTML='<div class="tablewrap"><table><caption>Holdout probability and ranking scores</caption><thead><tr><th>Model</th><th>Brier ↓</th><th>Log loss ↓</th><th>Average precision ↑</th></tr></thead><tbody>'+modelRows.map(([n,k])=>'<tr>'+cell(n)+['brier','logLoss','averagePrecision'].map(m=>cell(metrics[k][m].toFixed(4))).join('')+'</tr>').join('')+'</tbody></table></div>';
  const dim=280, base=310, x=f=>35+dim*f, y=f=>base-dim*f;
  const dots=metrics.model.reliability.map(v=>`<circle cx="${x(v.predicted)}" cy="${y(v.observed)}" r="${3+Math.sqrt(v.n)/9}" fill="#c3f985"><title>${pct(v.predicted)} predicted · ${pct(v.observed)} observed · ${v.n} hours</title></circle>`).join('');
  $('chart').innerHTML=`<svg viewBox="0 0 360 355" role="img" aria-label="Calibration chart; exact values are available in the table below."><path d="M35 30V310H315" fill="none" stroke="#759187"/><path d="M35 310L315 30" stroke="#759187" stroke-dasharray="5 5"/><text x="35" y="330" fill="#bdcec7" font-size="14">0%</text><text x="296" y="330" fill="#bdcec7" font-size="14">100%</text><text x="130" y="351" fill="#bdcec7" font-size="14">Predicted risk</text><text x="35" y="19" fill="#bdcec7" font-size="14">Observed peak rate</text>${dots}</svg>`;
  $('bins').innerHTML=`<details><summary>Show calibration values</summary><div class="tablewrap"><table><thead><tr><th>Predicted</th><th>Observed</th><th>Hours</th></tr></thead><tbody>${metrics.model.reliability.map(r=>'<tr>'+cell(pct(r.predicted))+cell(pct(r.observed))+cell(num(r.n))+'</tr>').join('')}</tbody></table></div><p>Uncalibrated tree Brier: ${metrics.uncalibrated.brier.toFixed(5)} vs calibrated: ${metrics.model.brier.toFixed(5)}. Calibration was fit on a separate time block and did not improve holdout Brier.</p></details>`;
}
function run(){
  last=null; $('copy').disabled=true; $('csv').disabled=true; $('error').textContent='';
  try{
    const time=$('time').value, lags=fields.slice(1).map(id=>$(id).valueAsNumber);
    const coverage=$('coverage').valueAsNumber, miss=$('miss').valueAsNumber;
    const risk=probability(model,time,lags);
    const d=decision(risk,coverage,miss), replay=choices[$('preset').value];
    const same=replay&&[time,...lags].every((v,i)=>v===replay[i]);
    $('risk').textContent=pct(risk);
    $('fill').style.width=risk*100+'%'; $('marker').hidden=d.threshold>=1;
    $('marker').style.left=Math.min(1,d.threshold)*100+'%';
    $('cutoff').textContent=d.threshold>=1?'No cost-effective cutoff':'Cutoff: '+pct(d.threshold);
    $('action').textContent=d.alert?'Bring in standby coverage':'Keep normal coverage';
    $('reason').textContent=`Expected missed-peak cost without coverage: ${num(d.noActionCost)} units. Standby coverage: ${num(coverage)} units.`;
    $('actual').textContent=same?`Historical outcome: ${num(replay[4])} rentals (${replay[4]>=LIMIT?'peak':'below threshold'}).`:'';
    last={targetHourLocal:time,lagCounts:lags,thresholdRentals:LIMIT,probability:risk,coverageCost:coverage,missedPeakCost:miss,alert:d.alert,actualRentals:same?replay[4]:null,modelVersion:model.version};
    const results=labels.map(([name,src])=>[name,evaluate(rows,src,coverage,miss)]);
    const best=Math.min(...results.map(([,r])=>r.cost));
    $('costs').innerHTML=`<div class="tablewrap"><table><caption>Strategy comparison · cost units</caption><thead><tr><th>Strategy</th><th>Alerts</th><th>False</th><th>Missed</th><th>Cost</th></tr></thead><tbody>${results.map(([name,v])=>`<tr${v.cost===best?' class="best"':''}>${cell(name)}${cell(num(v.alerts))}${cell(num(v.falseAlarms))}${cell(num(v.missed))}${cell(num(v.cost))}</tr>`).join('')}</tbody></table></div>`;
    $('copy').disabled=false; $('csv').disabled=false;
  }catch(e){
    $('error').textContent=e.message;
    $('risk').textContent='—'; $('fill').style.width='0%'; $('marker').hidden=true; $('cutoff').textContent='Decision cutoff —';
    $('action').textContent='Check your inputs'; $('reason').textContent=''; $('actual').textContent=''; $('costs').textContent='';
  }
}
function preset(){
  const row=choices[$('preset').value];
  if(row) fields.forEach((id,i)=>{$(id).value=row[i]});
  run();
}
function download(name,value,mime){
  const url=URL.createObjectURL(new Blob([value],{type:mime}));
  const link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
try {
  [model,metrics,rows]=await Promise.all(['model','metrics','holdout'].map(async p=>{
    const res=await fetch('./assets/'+p+'.json'); if(!res.ok) throw new Error('The model files could not be loaded. Reload to retry.'); return res.json();
  }));
  const sorted=rows.slice().sort((a,b)=>b[5]-a[5]);
  choices={peak:sorted.find(r=>r[4]>=LIMIT&&r[0].slice(11,13)==='17'),quiet:sorted.at(-1),border:rows.reduce((a,b)=>Math.abs(b[5]-.3)<Math.abs(a[5]-.3)?b:a)};
  renderEvidence(); preset(); $('run').disabled=false;
  $('forecast').onsubmit=e=>{e.preventDefault();run();};
  $('preset').onchange=preset;
  fields.forEach(id=>{$(id).oninput=()=>{$('preset').value='manual';last=null;$('copy').disabled=true;$('csv').disabled=true;$('actual').textContent='';$('action').textContent='Calculate to update';$('risk').textContent='—';$('fill').style.width='0%';$('marker').hidden=true;$('cutoff').textContent='Decision cutoff —';$('reason').textContent='';};});
  ['coverage','miss'].forEach(id=>{$(id).oninput=run;});
  $('copy').onclick=()=>{if(last) download('peakshift-decision.json',JSON.stringify(last,null,2),'application/json');};
  $('csv').onclick=()=>{
    if(!last) return;
    const columns='hour_local,lag_1,lag_24,lag_168,rentals,p_model,p_logistic,p_calendar,model_alert';
    download('peakshift-holdout.csv',columns+'\n'+rows.map(r=>[...r,Number(decision(r[5],last.coverageCost,last.missedPeakCost).alert)].join(',')).join('\n'),'text/csv');
  };
}catch(e){$('action').textContent='Model unavailable';$('error').textContent='The forecast files could not be loaded. Reload the page to retry.';console.error(e);}

