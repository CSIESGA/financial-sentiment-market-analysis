const $ = id => document.getElementById(id);
let modelInfo=[], internal, external, market;
const examples={positive:'The company reported record profits and raised its annual revenue forecast.',neutral:'The company announced that its annual shareholder meeting will take place next month.',negative:'The manufacturer cut its earnings guidance after reporting a sharp decline in quarterly sales.'};
document.querySelectorAll('.sample').forEach(b=>b.addEventListener('click',()=>{$('news').value=examples[b.dataset.example]}));
$('analyze').addEventListener('click',async()=>{
 const text=$('news').value.trim(); if(!text){$('predict-status').textContent='Enter a news headline first.';return}
 $('analyze').disabled=true;$('predict-status').textContent='Running local inference… first load may take longer.';$('predictions').innerHTML='';
 try{
 const d=await api('predict',{text,model:$('model').value});
 $('predictions').innerHTML=d.results.map(r=>'<article class="result"><small>MODEL '+r.model_id.toUpperCase()+'</small><h3>'+esc(r.model_name)+'</h3><h2 class="'+r.sentiment+'">'+esc(r.sentiment.toUpperCase())+'</h2>'+labels.map(l=>bar(l,r.probabilities[l],l)).join('')+'<p>Score: <strong>'+fmt(r.sentiment_score)+'</strong></p><p>Inference: '+fmt(r.latency_ms,2)+' ms<br>Initial load: '+fmt(r.load_ms,2)+' ms</p></article>').join('')+Object.entries(d.errors).map(([k,v])=>'<div class="result error">Model '+esc(k)+': '+esc(v)+'</div>').join('');
 $('predict-status').textContent='Completed '+d.results.length+' model(s).';
 }catch(e){$('predict-status').textContent='Error: '+e.message}finally{$('analyze').disabled=false}
});
function renderMetrics(){
 const d=$('dataset').value==='internal'?internal:external;if(!d)return;
 $('metrics-note').textContent=d.note+' · n = '+d.n;
 $('metric-bars').innerHTML=['accuracy','macro_f1'].map(k=>'<div><h3>'+ (k==='accuracy'?'Accuracy':'Macro-F1')+'</h3>'+Object.entries(d.models).map(([m,v])=>bar('Model '+m.toUpperCase()+(v.reference_only?' (reference only)':''),v[k],'',k==='accuracy'?pct:v=>fmt(v,4))).join('')+'</div>').join('');
 $('model-details').innerHTML=Object.entries(d.models).map(([m,v])=>{const info=modelInfo.find(x=>x.id===m)||{};const meta=internal?.models[m]||{};return '<article class="result"><h3>Model '+m.toUpperCase()+' · '+esc(info.name)+'</h3><p>'+esc(info.training)+'</p><p>Historical median latency: '+fmt(v.median_latency_ms,2)+' ms<br>Artifact size: '+(meta.model_bytes==null?'N/A':fmt(meta.model_bytes/1e6,2)+' MB')+'<br>Parameters: '+(meta.parameters?.toLocaleString()??'N/A')+'</p><h4>Per-class metrics</h4>'+table(['Class','P','R','F1','n'],labels.map(l=>{const p=v.per_class[l];return [l,fmt(p.precision),fmt(p.recall),fmt(p['f1-score']),p.support]}))+'<h4>Confusion matrix (counts)</h4>'+matrix(v.confusion_matrix)+'</article>'}).join('');
 $('distribution').innerHTML=d.class_counts?'<h3>External reference distribution</h3>'+labels.map(l=>bar(l+' (n='+d.class_counts[l]+')',d.class_counts[l]/d.n,l)).join('')+'<p>Ambiguous flags: '+d.ambiguous_count+'</p>':'';
}
$('dataset').addEventListener('change',renderMetrics);
function renderMarket(){
 if(!market)return;const m=$('market-model').value,h=Number($('horizon').value),o=$('return-type').value;
 const rows=market.market_results.filter(x=>x.horizon===h&&x.outcome===o),r=rows.find(x=>x.model===m);if(!r)return;
 const counts=market.event_status[h],s=r.tests.positive_negative,c=r.tests.spearman_score,mt=market.multiple_testing;
 $('market-counts').innerHTML=stat('Valid headlines',counts.valid)+stat('Right-censored headlines',counts.right_censored)+stat('Ticker-date events',r.n)+stat('Holm-significant tests',mt.holm_significant+' / '+mt.tested);
 const scale=Math.max(.001,...labels.map(l=>Math.abs(r.classes[l]?.mean??0)));
 $('market-charts').innerHTML='<div><h3>Mean return by predicted class</h3><p class="muted">Return (%), zero at center; symmetric range ±'+pct(scale)+'</p>'+labels.map(l=>signed(l+' (n='+ (r.classes[l]?.n??0)+')',r.classes[l]?.mean,scale,l)).join('')+'<p>Positive − negative: <strong>'+pp(s.mean_spread)+'</strong><br>Ticker-cluster bootstrap 95% CI: '+(s.ci95?s.ci95.map(pp).join(' to '):'N/A')+'</p></div><div><h3>Across-model Spearman correlation</h3><p class="muted">Score vs. return, range −1 to +1</p>'+rows.map(x=>signed('Model '+x.model.toUpperCase(),x.tests.spearman_score.effect,1,'',v=>fmt(v))).join('')+'</div>';
 $('market-tests').innerHTML='<h3>Statistical tests</h3>'+table(['Test','Effect','Original p','Holm p'],Object.entries(r.tests).map(([k,t])=>[({spearman_score:'Spearman score (rho)',spearman_ordinal:'Spearman ordinal (rho)',kruskal:'Kruskal-Wallis effect',positive_negative:'Mann-Whitney effect'})[k],fmt(t.effect),fmt(t.p,4),fmt(t.p_holm,4)]))+'<p class="muted">Nominal tests assume independence; sparse classes and overlapping event windows limit inference.</p>';
 $('industry').innerHTML='<h3>Industry descriptive statistics</h3>'+table(['Sector','Predicted class','Events','Mean return'],r.industries.map(x=>[x.sector.replaceAll('_',' '),x.label,x.n,pct(x.mean)]));
}
['market-model','horizon','return-type'].forEach(id=>$(id).addEventListener('change',renderMarket));
async function init(){
 try{await api('health');$('health').textContent='● Local API online · CPU inference'}catch(e){$('health').textContent='API unavailable'}
 const jobs=[
  api('models').then(x=>{modelInfo=x;renderMetrics();$('predict-status').textContent=x.filter(m=>m.available).length+' / 4 local artifacts detected'}),
  api('metrics/internal').then(x=>{internal=x;renderMetrics()}),
  api('metrics/external').then(x=>{external=x;renderMetrics();$('overview-result').textContent='External macro-F1: '+Object.entries(x.models).map(([m,v])=>m.toUpperCase()+' '+fmt(v.macro_f1,4)).join(' · ')+' | '+x.note}),
  api('market/summary').then(x=>{market=x;renderMarket();$('overview-data').insertAdjacentHTML('beforeend',stat('External headlines',x.news_count)+stat('Companies / sectors',x.ticker_count+' / '+x.sector_count))}),
  api('overview').then(x=>{$('overview-data').insertAdjacentHTML('afterbegin',stat('Training headlines',x.splits.train.rows)+stat('Cleaned corpus',x.retained)+stat('NLP models',4))})
 ];
 const done=await Promise.allSettled(jobs);if(done.some(x=>x.status==='rejected'))$('health').textContent='API online · some research results unavailable';
}
init();
