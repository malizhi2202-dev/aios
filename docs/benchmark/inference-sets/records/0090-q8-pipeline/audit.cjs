// Check the archived run matrix without starting another model process.
const fs=require('node:fs'),assert=require('node:assert/strict'),{execFileSync}=require('node:child_process');
const groups={
 k34:'speeda1 speedh1 speedd1 speedp1 speedg1 speedz1 speedz2 speedg2 speedp2 speedd2 speedh2 speeda2',
 room:'speeda3 speedp3 speedp4 speeda4',long:'longa1 longp1 longp2 longa2',
 fixed:'fixeda1 fixedp1',multi:'multia1 multip1 multip2 multia2'
};
function read(file){return fs.readFileSync(__dirname+'/'+file,'utf8').trim().split(/\r?\n/);}
function invoke(file,tags){return execFileSync(process.execPath,[__dirname+'/'+file,...tags],{encoding:'utf8'});}
const anchor={};
let runs=0;
for(const [group,seq] of Object.entries({...groups,quick:'quickz1',wide:'widez1'})){
 const tags=seq.split(' '),data=JSON.parse(invoke('check.cjs',tags));
 if(group in groups)assert.deepEqual(JSON.parse(read(group+'.json').join('\n')),data);
 for(const tag of tags){
  const lines=read(tag+'.txt'),get=k=>lines.filter(l=>l.startsWith(k+'='));
  const cfg=JSON.parse(lines[0]);
  const rows=get('done').map(l=>[l.match(/stop=(\w+)/)[1],JSON.parse(l.split(' tokens=')[1])]);
  const expected=group==='long'?1:['quick','wide'].includes(group)?4:32;
  assert.equal(rows.length,expected);
  const width=['multi','wide'].includes(group)?4:1;
  assert.equal(get('wave').length,expected/width);
  for(const wave of get('wave'))assert(wave.includes(' lanes='+width+' '));
  for(const [file,hash] of Object.entries(cfg.hashes)){
   const key='file:'+file;
   anchor[key]??=hash;
   assert.equal(hash,anchor[key],file);
  }
  const key=group==='wide'?'quick':group==='multi'||group==='room'?'k34':group;
  const keyReq='req:'+key;
  anchor[keyReq]??=get('request');
  assert.deepEqual(get('request'),anchor[keyReq]);
  anchor[key]??=rows;
  const changed=rows.flatMap((r,i)=>JSON.stringify(r)===JSON.stringify(anchor[key][i])?[]:[i]);
  assert.deepEqual(changed,tag.startsWith('speedh')?[1]:tag.startsWith('speedz')?[1,30]:[],tag);
  if(group==='fixed')assert.deepEqual(data[tag].wrong,[4,8,25,26]);
  runs++;
 }
 if(group in groups)process.stdout.write(invoke('report.cjs',tags));
}
console.log(runs,'verified logs, including known changed outputs');
