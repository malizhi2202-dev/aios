// Pipe check.cjs JSON into this script. Only render paired runs.
const fs=require('node:fs'),assert=require('node:assert/strict');
const {results,changes}=JSON.parse(fs.readFileSync(0,'utf8'));
assert(Object.values(changes).every(v=>v.length===0));
const groups=[[1,'base','flash'],[2,'two','pair'],[4,'quad','four'],[8,'wide','multi']];
const f=n=>n.toFixed(2), pct=n=>f(n*100)+'%';
const rows=[];
for(const [width,a,b] of groups) {
 if(!results[a]||!results[b])continue;
 for(const [mode,name] of [[a,'MTP'],[b,'DFlash2']]){
  const tags=Object.keys(changes).filter(t=>t.replace(/\d+$/,'')===mode);
  const key=width===1?'all':'short';
  const m=results[mode][key],r=results[mode].resources;
  const mean=k=>r.reduce((s,v)=>s+v[k],0)/r.length;
  const peak=k=>Math.ceil(Math.max(...r.map(v=>v[k])));
  const rate=tags.map(t=>'['+f(results[t][key].tps)+']('+t+'.txt)').join(' / ');
  const delta=mode===a?'—':pct(m.tps/results[a][key].tps-1).replace('-','−');
  const line=v=>'| '+[width,name,...v].join(' | ')+' |';
  rows.push([
   line([rate,f(m.tps),delta,f(m.e2e),f(m.medianPerRequestTps),Math.round(m.medianTTFTms),Math.round(m.gapP95ms)]),
   line([m.accepted+'/'+m.attempts,pct(m.accepted/m.attempts),f(m.draftMs),m.widthMax,m.saturatedSteps,f(m.perStep),f(m.miss)]),
   line([f(mean('cpuPct32')),f(mean('gpuPct')),peak('peakWorkingMiB'),peak('peakMiB'),tags.map(t=>'['+t+']('+t+'.csv)').join(' / ')]),
  ]);
 }
}
function table(i,title,header) {
 console.log('### '+title+'\n');
 console.log('| 路数 | 草稿 | '+header+' |');
 console.log('| ---: | --- | '+header.split(' | ').map(()=> '---:').join(' | ')+' |');
 for(const r of rows)console.log(r[i]);
 console.log('');
}
table(0,'首字后实测与含首字吞吐','两次实测 | 合并 | 变化 | 含首字 | 每路中位 | 首字中位 ms | 步间隔 P95 ms');
table(1,'接受与开销','接受 / 提议 | 接受率 | 草稿 ms/词元 | 最大验证宽度 | 满 16 位置步数 | 每步生成 | 每词元未命中');
table(2,'进程与整卡采样','CPU 均值 % | GPU 均值 % | 工作集峰值 MiB | 显存峰值 MiB | 采样');

