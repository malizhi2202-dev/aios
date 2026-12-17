// Count software unpack operations from the actual batch width, not DRAM transactions.
const fs=require('node:fs'),assert=require('node:assert/strict');
const dir=process.argv[2]||'output/cpu-ffn';
const sets=process.argv.length>3?process.argv.slice(3):['replay','mixed','fresh'];
for(const tag of sets){
 const s=JSON.parse(fs.readFileSync(dir+'/'+tag+'-summary.json'));
 console.log(tag,'version workload C | steps by width | Q4 passes | Q6 passes | weighted 16x256 unpacks M | mean ms by width');
 for(const r of s.cells.filter(r=>r.kind==='set'&&r.c>1)){
  const text=fs.readFileSync(dir+'/'+tag+'/'+r.arm+'.log','utf8');
  const rounds=text.split(/^END\r?$/m).filter(x=>x.includes('CASE\tset '+r.c+' '+r.n+'\t'));
  const current=['fast','flow'].includes(r.arm);
  assert.equal(rounds.length,r.rounds.length);
  const groups=Array.from({length:5},()=>[0,0]);
  let four=0,six=0;
  for(const str of rounds)for(const line of str.split('\n').filter(l=>l.startsWith('STEP\t'))){
    const a=JSON.parse(line.slice(5)),n=a[1];
    const row=groups[n<5?0:n<=8?1:n<=16?2:n<=32?3:4];
    row[0]++;row[1]+=a[7]-a[6];
    four+=current&&n>8&&n<=32?Math.ceil(n/8):1;
    six+=!current&&n>=5&&n<=8?2:1;
  }
  const counts=groups.map(v=>v[0]/rounds.length);
  assert.equal(counts.reduce((a,b)=>a+b),r.forwards);
  four/=rounds.length;six/=rounds.length;
  const blocks=9728*2560/(16*256);
  const total=(four*90+six*18)*blocks;
  console.log(r.arm,r.kind,r.c,counts.join('/'),four,six,(total/1e6).toFixed(3),groups.map(([n,t])=>n?(t/n/1000).toFixed(2):'-').join('/'));
 }
}
