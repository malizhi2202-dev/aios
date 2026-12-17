const fs=require('fs'),assert=require('node:assert/strict');
const block=process.argv.includes('--block');
const s=fs.readFileSync((process.argv[2]||'output/cpu-ffn')+(block?'/block.log':'/tiles.log'),'utf8');
const groups={};
for(const [,name,n,k,i,us] of s.matchAll(/TILE (\w+) (\d+) (\d) (\d) (\d+)/g)){
 const a=((groups[name+' '+n]??=[])[k]??=[]); assert.equal(+i,a.length);a.push(+us);
}
const median=v=>{assert.equal(v.length,7);const a=v.slice(1).sort((x,y)=>x-y);return (a[2]+a[3])/8;};
for(const [key,v] of Object.entries(groups)){
 const t=v.map(median);
 console.log(key,t.map(Math.round).join('/'),t.slice(1).map(x=>(100*x/t[0]-100).toFixed(1)+'%').join(' '));
}
assert(s.includes('test result: ok.')&&Object.keys(groups).length===(block?36:22));
