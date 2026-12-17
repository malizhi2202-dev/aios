// Offline conversion of calibration 0024. Runtime keys have no offset, layer, or model ID.
const fs=require('node:fs'),assert=require('node:assert/strict');
const old='docs/benchmark/inference-sets/records/0024-cpu-route';
const route=fs.readFileSync(old+'/route.dat');
const hist=new Map();
for(let l=0;l<36;l++){
 const mixed=l<4||l>=30||l%3===0?6:4;
 const shapes=[[4096,2560,4],[1024,2560,4],[1024,2560,mixed],[2560,4096,4],[9728,2560,4],[9728,2560,4],[2560,9728,mixed]];
 for(let m=0;m<7;m++){
    const k=shapes[m].join(',');
    if(!hist.has(k))hist.set(k,Array.from({length:65},()=>[0,0,0,0]));
    for(let n=9;n<=64;n++){
      const code=route[(l*7+m)*65+n];
      const i=[0,6,8,16].indexOf(code);assert(i>=0);hist.get(k)[n][i]++;
    }
 }
}
const table=Array.from(hist,([k,h])=>[k,h.map(v=>[0,6,8,16][v.indexOf(Math.max(...v))])]);
module.exports='fn base((rows,cols,bits):Shape,n:usize)->u8{\n if n<=8{return 0}\n match (rows,cols,bits){\n'+
 table.map(([k,a])=>'    ('+k+')=>['+a+'][n],').join('\n')+'\n    (_,_,4)=>8, _=>0,\n }\n}\n';
