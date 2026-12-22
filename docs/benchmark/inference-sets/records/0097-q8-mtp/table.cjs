// node audit.cjs base1_1 ... | node table.cjs
const {runs,totals}=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const fmt=(v,d=2)=>Number(v).toFixed(d);
const title={base:'MTP 基线',mtp:'MTP 合批与 KV',ram:'扩槽',gpu:'共享专家 GPU',mix:'三项合用',cpu:'MTP 与扩槽',both:'MTP 与共享专家',memgpu:'扩槽与共享专家'};
const rate=(a,b)=>fmt(100*(a/b-1))+'%';
const rows=[];
for(const [key,x] of Object.entries(totals)){
 const width=key.at(-1),mode=key.slice(0,-1),base=totals['base'+width];
 const entries=Object.entries(runs).filter(([tag])=>tag.startsWith(key+'_'));
 const list=entries.map(([k,v])=>'['+fmt(v.tps)+']('+k+'.txt)').join(' / ');
 const peak=k=>Math.ceil(Math.max(...entries.map(([,r])=>r[k])));
 const avg=k=>fmt(entries.reduce((s,[t,r])=>s+r[k],0)/entries.length);
 const caps=[...new Set(entries.map(([,r])=>r.cap))].join('/');
 const delta=mode==='base'||x.requests!==base.requests?'—':rate(x.tps,base.tps);
 const line=(...a)=>'| '+[width,title[mode],...a].join(' | ')+' |';
 rows.push([
 line(list,fmt(x.tps),delta,fmt(x.e2e),fmt(x.perLane),Math.round(x.medianMs),Math.round(x.gap95)),
 line(caps,fmt(x.cpuHit),fmt(x.resident),fmt(x.readMiB),fmt(x.draft),fmt(x.moe),fmt(x.wait),fmt(x.hot)),
 line(avg('cpu'),avg('gpu'),peak('rss'),peak('device'),entries.map(([t])=>'['+t+']('+t+'.csv)').join(' / ')),
 ]);
}
function table(idx,label,header){
 console.log('### '+label+'\n');
 console.log('| 路数 | 方案 | '+header+' |');
 console.log('| ---: | --- | '+header.split(' | ').map(()=>'---:').join(' | ')+' |');
 for(const r of rows)console.log(r[idx]);
 console.log('');
}
table(0,'吞吐和延迟','每轮 token/s | 合并 | 变化 | 含首字 | 每路中位 | 首字中位 ms | 提交间隔 P95 ms');
table(1,'命中率及每个输出词元的开销','CPU 槽 | CPU 命中 % | 总驻留命中 % | 冷读 MiB | 草稿 ms | MoE ms | 冷等待 ms | 热等待 ms');
table(2,'资源','CPU 均值 % | GPU 均值 % | 工作集峰值 MiB | 显存峰值 MiB | 采样');
