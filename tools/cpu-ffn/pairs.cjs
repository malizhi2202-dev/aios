const fs=require('fs'),assert=require('node:assert/strict');
const root=process.argv[2]||'output/cpu-ffn';
const get=f=>fs.readFileSync(root+'/'+f,'utf8').replaceAll('\r\n','\n');
const extract=f=>get(f).split(/^END$/m).find(b=>b.includes('CASE\tset 8 96\t')).split('\n');
const sig=lines=>lines.filter(l=>l.startsWith('ROW\t')).map(l=>l.split('\t').filter((_,i)=>![5,6,9].includes(i)));
const lines=extract('pairs/paired.log'),ref=extract('replay/fast.log');
assert.equal(sig(lines).length,96);assert.deepEqual(sig(lines),sig(ref));
const widths=new Map();
for(const line of lines.filter(l=>l.startsWith('STEP'))){
 const p=JSON.parse(line.slice(5))[1];widths.set(p,(widths.get(p)||0)+1);
}
const parts=get('pairs/paired.err').split('PAIRS_END');
assert.equal(parts.length,3);
const actual=Array.from({length:4},()=>new Map());
for(const [,kind,n,a] of parts[1].matchAll(/PAIR (\d) (\d+) (\[.*?\])/g)){
 assert(!actual[kind].has(+n));actual[kind].set(+n,JSON.parse(a));
}
for(const [j,m] of actual.entries()){
 if(j!==3)for(const [n,count] of widths){
    if(n>32||n<(j===1?5:9))continue;
    assert.equal(m.get(n)?.[0],count*(j===0?36:18),'matrix '+j+' width '+n);
 }
 const total=[0,0,0,0,0];let elements=0;
 for(const [n,r] of m){for(let i=0;i<5;i++)total[i]+=r[i];elements+=r[0]*n*[9728,2560,2560,1][j];}
 const [count,a,b,c,d]=total;
 const delta=(x,y)=>(100*(y/x-1)).toFixed(2)+'%';
 console.log(['Gate/Up','Down Q6','Down Q4','top1'][j],count,elements,((a+c)/1e6).toFixed(2),((b+d)/1e6).toFixed(2),delta(a+c,b+d),delta(a,b),delta(c,d));
}
