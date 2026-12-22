// Hold stdin open and await output before sending the next request group.
const {spawn}=require('node:child_process'),{createInterface}=require('node:readline');
const fs=require('node:fs'),assert=require('node:assert/strict');
const dir=__dirname+'/',fd=fs.openSync(dir+(process.argv[2]==='second'?'live2.txt':'live.txt'),'wx');
const qs=fs.readFileSync(dir+'../../0092-auto.tsv','utf8').trim().split(/\r?\n/).slice(1,11).map(l=>l.split('\t')[6]);
const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
const args=['aios-inference-lab/q8-auto.cjs','--limit=4','--trace'];
const child=spawn(process.execPath,args,{env,windowsHide:true,stdio:['pipe','pipe',fd]});
const record=s=>fs.writeSync(fd,s+'\n');
const widths=[],got=[];
function send(rows){
 record(JSON.stringify({send:rows,at:Date.now()}));
 child.stdin.write(rows.join('\n')+'\n');
}
record(JSON.stringify({args,env:'No AIOS variables',start:Date.now()}));
const timer=setTimeout(()=>{child.stdin.end();process.exitCode=1;record('timeout');},120000);
createInterface({input:child.stdout}).on('line',line=>{
 record(line);
 if(line.startsWith('preload_ready '))send(qs.slice(0,1));
 if(line.startsWith('schedule='))widths.push(line);
 if(!line.startsWith('done='))return;
 got.push(JSON.parse(line.split(' tokens=')[1]));
 if(got.length===1)send(qs.slice(1,9));
 if(got.length===9)send(qs.slice(9));
 if(got.length===10)child.stdin.end('/exit\n');
});
child.on('close',status=>{
 clearTimeout(timer);record(JSON.stringify({status,finished:Date.now()}));fs.closeSync(fd);
 assert.equal(status,0);
 assert.deepEqual(widths.map(l=>+l.match(/lanes=(\d+)/)[1]),[1,8,1]);
 for(const [i,k] of ['10 cold=Off','12 cold=Decode','10 cold=Off'].entries())assert(widths[i].includes('threads='+k+' '));
 const expected=fs.readFileSync(dir+'auto1.txt','utf8').split(/\r?\n/).filter(l=>l.startsWith('done=')).slice(0,10).map(l=>JSON.parse(l.split(' tokens=')[1]).slice(0,4));
 assert.deepEqual(got,expected);
 console.log('Live 1/8/1 output prefixes OK');
});
