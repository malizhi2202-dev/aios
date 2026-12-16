const fs=require('node:fs'), assert=require('node:assert/strict'), crypto=require('node:crypto');
const csv=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const layers=csv('layers.csv').slice(1).map(l=>l.split(','));
const top=csv('channels.csv').slice(1).filter(l=>l.split(',')[1]==='1').map(l=>l.split(','));
assert.equal(top.length,36);
const log=f=>csv(f).filter(l=>l.startsWith('ROW\t')).filter(l=>l.split('\t')[2]!=='11').map(l=>l.split('\t')).map(r=>[+r[3],r[6],JSON.parse(r[12])]);
const base=log('base.log');assert.deepEqual(log('mask9728.log'),base);
const singles=[2290,7640].map(c=>{
 const a=log('mask'+c+'.log');assert.equal(a.length,32);
 const diff=[];
 for(const [i,stop,tokens] of a){
  const ref=base[i];assert.equal(ref[0],i);
  let p=0;while(p<tokens.length&&p<ref[2].length&&tokens[p]===ref[2][p])p++;
  if(tokens.length!==p||ref[2].length!==p||ref[1]!==stop)diff.push([i,p,ref[2][p]??'end',tokens[p]??'end']);
 }
 return {channel:c,changes:diff.length,first:diff.filter(x=>x[1]===0).length,diff};
});
console.log(singles);
fs.writeFileSync('single-results.json',JSON.stringify(singles,null,2));
const evidence='../../docs/benchmark/inference-sets/records/'+require('node:path').basename(csv('set.txt')[0]).slice(0,4)+'-ffn';
fs.mkdirSync(evidence);
for(const f of fs.readdirSync('.').filter(f=>/\.(log|err)$/.test(f)||['layers.csv','replay.csv','hashes.txt','single-results.json','changed-ids.tsv','first.tsv'].includes(f))){
 fs.copyFileSync(f,evidence+'/'+f+(/\.(log|err)$/.test(f)?'.txt':''),fs.constants.COPYFILE_EXCL)
}
const fmt=x=>Number(x).toFixed(2);
const body=layers.map((r,i)=>{
 assert.equal(+r[0],i);assert.equal(+top[i][0],i);
 return '| '+[i,top[i][2],fmt(top[i][3]*100),fmt(r[2]),fmt(r[8]),i?fmt(r[12]):'—',fmt(r[15]),fmt(r[16]),r[17]].join(' | ')+' |';
}).join('\n');
fs.writeFileSync('table.md',body+'\n');
fs.writeFileSync(evidence+'/channels-top20.csv',csv('channels.csv').filter((x,i)=>!i||+x.split(',')[1]<=20).join('\n')+'\n');
const names=['base.log','trace.log','replay.csv','layers.csv','single-results.json','single-target/release/examples/workload.exe','channels.exe','replay.exe'];
fs.appendFileSync(evidence+'/hashes.txt','\n'+names.map(f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex')+'  '+f).join('\n')+'\n');


