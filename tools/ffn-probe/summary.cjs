const fs=require('node:fs'),assert=require('node:assert/strict');
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const csv=f=>read(f+'.csv').slice(1).map(l=>l.split(',').map(Number));
const P=csv('positions'),A=csv('links'),R=csv('replay');
const log=f=>read(f+'.log').filter(x=>x.startsWith('ROW\t')).map(l=>l.split('\t')).filter(r=>r[2]!=='11').sort((x,y)=>x[3]-y[3]).map(r=>[+r[3],+r[4],r[6],JSON.parse(r[12])]);
const base=log('base'),ref=log('first');
assert.deepEqual(log('trace'),base);
assert.equal(base.length,32);assert.equal(ref.length,32);
const counts=base.map(r=>r[3].length);
for(let i=0;i<32;i++){assert.equal(i,base[i][0]);assert.deepEqual(ref[i][3],base[i][3].slice(0,1))}
let n=0;
for (let i=0;i<P.length;i+=36){
  const [id,p,tok]=P[i];assert.equal(tok,base[id][3][p]);
  for(let j=0;j<36;j++)assert.deepEqual(P[i+j].slice(0,4),[id,p,tok,j]);
  n++;
}
assert.equal(n,counts.reduce((a,b)=>a+b,0));
assert.equal(A.length,(n-64)*36);assert.equal(R.length,36*32);
assert(P.concat(A,R).every(row=>row.every(Number.isFinite)));
const mean=(a,i)=>a.reduce((s,r)=>s+r[i],0)/a.length;
const pct=(a,i,d=1)=>+(100*mean(a,i)/d).toFixed(3);
const links=(a,i)=>pct(a,i,973);
const heads='layer,ffn_norm_percent,energy10,energy25,energy50,nonzero_percent,blocks256,raw_recall,prev_recall,shuffled_recall,other_recall,static_test,knn_test,err10,err25,err50,prev_err50,first_changed'.split(',');
function stats(l){
 const p=P.filter(r=>r[1]&&(l<0||r[3]===l)),a=A.filter(r=>l<0||r[2]===l),r=R.filter(r=>l<0||r[0]===l),t=a.filter(x=>x[0]>=16&&x[2]>0);
 const v=[l,...[4,5,6,7].map(i=>pct(p,i)),pct(p,8,9728),+mean(p,9).toFixed(3),links(p,10),...[3,4,5].map(i=>links(a,i)),...([6,7].map(i=>t.length?links(t,i):'')),...[4,5,6,7].map(i=>pct(r,i))];
 return v;
}
console.log(Object.fromEntries(heads.map((h,i)=>[h,stats(-1)[i]])));
const rows=[],delta=[];
for(let l=0;l<36;l++){
 const v=stats(l);
 if(fs.existsSync('drop'+l+'.log')){
   const dr=log('drop'+l);assert.equal(dr.length,32);
   const diff=dr.filter(([i,len,stop,t])=>{assert.equal(len,ref[i][1]);return t[0]!==ref[i][3][0]}).map(r=>r[0]);
   v.push(diff.length);delta.push([l,...diff]);
 }
 rows.push(v)
}
console.log('token count',n,'eos',base.filter(x=>x[2]==='eos').length,'max norm delta',Math.max(...R.map(r=>r[3])),'all38',P.filter(r=>r[1]&&r[9]===38).length,'wins',rows.filter(r=>r[12]>r[11]).length);
console.log('all changes',rows.map(r=>r[17]).join(' '));
for (const l of [0,1,2,7,14,16,23,33,35])console.log(rows[l].join(','));
if(delta.length===36){
 fs.writeFileSync('layers.csv',[heads,...rows].map(r=>r.join(',')).join('\n')+'\n');
 fs.writeFileSync('changed-ids.tsv',delta.map(r=>r.join('\t')).join('\n')+'\n');
}
