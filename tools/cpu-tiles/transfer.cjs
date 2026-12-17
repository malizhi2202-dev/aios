const fs=require('node:fs'),assert=require('node:assert/strict');
const root=process.argv[2]||'output/cpu-tiles',partial=process.argv.includes('--partial');
const get=f=>fs.readFileSync(root+'/'+f,'utf8').trim().replaceAll('\r\n','\n');
const {small,transfer}=require('./plan.cjs');
const cells=[],refs=new Map(),resources=[];
const prompts=get('transfer/prompts.tsv').split('\n').map(x=>x.split(' ').length);
for(const x of ['prompts.tsv','set.tsv','set.txt'])assert.equal(get('fresh/'+x),get('transfer/'+x));
const limits=get('transfer/set.tsv').split('\n').slice(1).map(x=>+x.split('\t')[3]);
assert.deepEqual(JSON.parse(get('transfer/plan.json')),transfer);
const order=get('transfer/order.tsv').split('\n').map(x=>x.split('\t'));
const expected=transfer.flatMap(x=>x.commands.map(c=>[x.arm,c,x.round]));
assert.deepEqual(order.map(([i,t,a,c,r,d,k],j)=>{assert.equal(+i,j);return [a,c,+k]}),expected.slice(0,order.length));
if(!partial){
 assert.equal(order.length,50);
 const lines=get('transfer/events.txt').split('\n').map(s=>s.split(' '));
 assert.equal(lines.length,20);
 assert(get('transfer.time').includes('exit=0'));
 let prev=Date.parse(get('fresh/events.txt').split(' ').at(-1));
 const csv=get('transfer.csv').split('\n').slice(1).map(x=>x.split(','));
 for(const [i,job] of transfer.entries()){
   const tag=job.arm+job.round,x=lines[2*i],y=lines[2*i+1];
   assert.deepEqual(x.slice(0,2),['start',tag]);assert.deepEqual(y.slice(0,3),['exit',tag,'0']);
   assert(Date.parse(x[3])>=prev&&Date.parse(y[3])>=Date.parse(x[3]));prev=Date.parse(y[3]);
   const rows=csv.filter(r=>r[1]===tag);assert(rows.length&&rows.every(r=>r[2]===x[2]));
   resources.push({tag,peak:Math.max(...rows.map(r=>+r[5])),ac:[...new Set(rows.map(r=>r[7]))]});
 }
}
let pairs=0,warm=0,tokens=0;
const sum=a=>a.reduce((s,v)=>s+v,0),p95=a=>[...a].sort((x,y)=>x-y)[Math.ceil(a.length*.95)-1];
for(const arm of small){
 const jobs=order.filter(r=>r[2]===arm);if(!jobs.length)continue;
 const err=get('transfer/'+arm+'.err');
 const trace=err.split('\n').filter(l=>l.startsWith('TUNE '));
 const blocks=get('transfer/'+arm+'.log').split(/^END$/m).slice(0,-1);
 if(!partial){
   assert.equal(blocks.length,10);assert.equal(trace.length,10);
   assert.equal(err.split('TILE_MODE='+arm).length,3);assert.equal(err.split('gguf ').length,3);
 }
 for(const [j,block] of blocks.slice(0,jobs.length).entries()){
    const [header,...rows]=block.trim().replace(/^READY\n/,'').split('\n');
    const [label,cmd,ustr,steps]=header.split('\t');
    assert.equal(label,'CASE');assert.equal(cmd,jobs[j][3]);
    const [kind,cstr,nstr]=cmd.split(' '),n=+nstr,c=+cstr,us=+ustr;
    assert.equal(rows.length,n);
    let count=0;const first=[],end=[],gaps=[];
    for(const [i,r] of rows.entries()){
       const [name,id,input,seq,stamp]=r.split('\t'),ids=JSON.parse(seq),ts=JSON.parse(stamp);
       assert.equal(name,'ROW');assert.equal(+id,i);assert.equal(+input,prompts[i%32]);
       assert.equal(ids.length,kind==='warm'?4:limits[i%32]);
       assert.equal(ts.length,ids.length+1);
       assert(ts.every((t,k)=>!k||t>=ts[k-1]));
       first.push((ts[1]-ts[0])/1000);end.push((ts.at(-1)-ts[0])/1000);
       gaps.push(...ts.slice(2).map((v,k)=>(v-ts[k+1])/1000));
       count+=ids.length;
       if(kind==='warm'){warm++;continue;}
       if(!refs.has(i%32)){assert(arm==='off'&&c===1);refs.set(i%32,seq);}
       else{assert.equal(seq,refs.get(i%32),arm+' '+cmd+' '+i);pairs++;}
    }
    const tps=1e6*count/us;assert.equal(tps.toFixed(2),jobs[j][4]);
    if(kind==='warm')continue;
    tokens+=count;
    if(!partial&&c>=48&&arm!=='off'){
       const counts=JSON.parse(trace[j].slice(trace[j].lastIndexOf('[')));
       assert(counts[2]+counts[3]>0);
       if(['share','joint'].includes(arm))assert(counts[4]+counts[5]>0);
    }
    let cell=cells.find(x=>x.arm===arm&&x.c===c);
    if(!cell){cell={arm,c,n,count,steps:+steps,rounds:[],us:0,first:[],end:[],gaps:[]};cells.push(cell);}
    assert.equal(count,cell.count);assert.equal(+steps,cell.steps);
    cell.us+=us;cell.rounds.push(tps);cell.first.push(...first);cell.end.push(...end);cell.gaps.push(...gaps);
 }
}
for(const r of cells){
 r.tps=r.count*r.rounds.length*1e6/r.us;
 for(const k of ['first','end','gaps']){r[k+'95']=p95(r[k]);delete r[k];}
 const baseline=cells.find(x=>x.arm==='off'&&x.c===r.c);
 r.change=100*(r.tps/baseline.tps-1);
 console.log(r.arm,r.c,r.tps.toFixed(2),r.change.toFixed(2),r.rounds.map(v=>v.toFixed(2)).join('/'));
}
console.log('small pairs',pairs,'tokens',tokens,'warm',warm);
if(!partial){
 assert.equal(refs.size,32);assert.equal(pairs,2528);assert.equal(cells.length,20);assert.equal(warm,80);
 const obj={pairs,tokens,warm,cells,resources};
 if(process.argv.includes('--save'))fs.writeFileSync(root+'/transfer-summary.json',JSON.stringify(obj,null,2)+'\n',{flag:'wx'});
 if(fs.existsSync(root+'/transfer-summary.json'))assert.deepEqual(obj,JSON.parse(get('transfer-summary.json')));
}
