const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const values=(ls,key,k)=>ls.filter(l=>l.startsWith(key+'=')).map(l=>Number(l.split(' '+k+'=')[1].split(' ')[0]));
const sum=(ls,key,k)=>values(ls,key,k).reduce((a,b)=>a+b,0);
const round=n=>Number(n.toFixed(4));
const stats=ls=>{
  const tokens=sum(ls,'wave','decoded');
  const rate=tokens/(sum(ls,'wave','last')-sum(ls,'wave','first'));
  const ttft=values(ls,'done','ttft').sort((a,b)=>a-b);
  return {requests:ttft.length,tokens,tps:round(rate),p95:round(ttft[Math.ceil(ttft.length*.95)-1]),
    misses:sum(ls,'phase','gen_miss'),fused:sum(ls,'phase','gen_fuse'),accepted:sum(ls,'wave','accepted'),
    shared:sum(ls,'shared_cpu','batches'),swaps:sum(ls,'state_swap','saves'),
    waitMsToken:round(sum(ls,'phase','gen_wait')/tokens),pleMsToken:round(sum(ls.filter(l=>l.includes(' stage=gen ')),'core','ple')/1e6/tokens)};
};
const result={};
for(const width of [1,2,4,8]){
  const hist=i=>read(path.join(__dirname,'../../inference-sets/records/0098-q8-layout/mix'+width+'_'+i+'.txt'));
  const one=hist(1),two=hist(2);
  const live=stats(read(path.join(__dirname,'active'+width+'.txt'))),original=stats(one.concat(two));
  for(const k of ['tokens','accepted','misses','fused','shared','swaps'])assert.equal(live[k]*2,original[k],k);
  result[width]={live,original,changePct:round((live.tps/original.tps-1)*100)};
}
console.log(JSON.stringify(result,null,2));
