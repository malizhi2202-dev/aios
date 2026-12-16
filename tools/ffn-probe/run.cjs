const fs=require('node:fs'),path=require('node:path'),cp=require('node:child_process'),assert=require('node:assert/strict');
const dir=path.resolve('output',process.argv[2]||'ffn-study');
const model=path.resolve('models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf');
const set=process.argv[3]||cp.execFileSync('node',['tools/New-InferenceSet.cjs'],{encoding:'utf8'}).trim();
console.log(set);fs.writeFileSync(dir+'/set.txt',set,{flag:'wx'});
const first=dir+'/first.tsv';
fs.writeFileSync(first,fs.readFileSync(set,'utf8').replace(/^(\d+\t\d+\t\d+\t)\d+\t/gm,(_,p)=>p+'1\t'));
function run(name,drop){
 const env={...process.env};delete env.FFN_DROP;
 if(drop!==undefined)env.FFN_DROP=String(drop);
 const result=cp.spawnSync(dir+'/'+(name==='base'?'control':'probe')+'.exe',[model,'cpu',drop===undefined?path.resolve(set):first,'1'],{cwd:dir,env,encoding:'utf8'});
 fs.writeFileSync(dir+'/'+name+'.log',result.stdout||'',{flag:'wx'});
 fs.writeFileSync(dir+'/'+name+'.err',result.stderr||'');
 if(result.status!==0)throw result.error||Error(result.stderr);
 const rows=result.stdout.split(/\r?\n/).filter(x=>x.startsWith('ROW\t')).map(x=>x.split('\t'));
 assert.equal(rows.length,33);console.log(new Date().toISOString(),name,rows.length);
 return rows.map(r=>[...r.slice(1,7),JSON.parse(r[12])]);
}
const base=run('base');assert.deepEqual(run('trace'),base);
const ref=run('first',36);
for(let i=0;i<32;i++)assert.deepEqual(ref[i][6],base[i][6].slice(0,1));
for(let l=0;l<36;l++)run('drop'+l,l);
