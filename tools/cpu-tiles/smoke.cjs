const fs=require('fs'),cp=require('child_process'),path=require('path'),assert=require('assert/strict');
const {models,encode}=require('./prompt.cjs'),small=process.argv[2]==='small';
const root='output/cpu-tiles/',dir=root+'smoke-'+(small?'small':'big');
fs.mkdirSync(dir);
fs.copyFileSync('output/cpu-route/fresh/set.tsv',dir+'/set.tsv');
for(const f of ['heads.bin','tails.bin'])fs.copyFileSync(root+f,dir+'/'+f);
fs.writeFileSync(dir+'/prompts.tsv',encode(dir+'/set.tsv'));
let ref=null;
for(const mode of ['off','joint']){
 const p=cp.spawnSync(path.resolve(root+'target-tiles/release/examples/'+(small?'transfer':'paired_cpu')+'.exe'),[path.resolve(models[+small])],{cwd:dir,encoding:'utf8',windowsHide:true,maxBuffer:10**7,input:small?'warm 8 8\nwarm 16 16\nwarm 64 64\ndone\n':'warm 8 8\nset 16 16\ndone\n',env:{...process.env,AIOS_CPU_THREADS:'12',AIOS_CPU_REPACK:'1',FFN_PIPE:'base',AIOS_CPU_FORECAST:'3',HEAD_MODE:'adaptive',SMALL_SHARE:'0',MATRIX_AUDIT:'0',TILE_MODE:mode}});
 fs.writeFileSync(dir+'/'+mode+'.log',p.stdout||'');fs.writeFileSync(dir+'/'+mode+'.err',p.stderr||'');
 console.log(mode,p.status,p.stderr.slice(-450));assert.equal(p.status,0);
 const rows=p.stdout.split('\n').filter(l=>l.startsWith('ROW')).map(l=>l.split('\t')[small?3:8]);
 if(ref)assert.deepEqual(rows,ref);
 else ref=rows;
}
console.log(ref.length,'matched');
