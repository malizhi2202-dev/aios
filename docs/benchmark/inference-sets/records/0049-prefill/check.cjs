const fs = require('node:fs');
const assert = require('node:assert/strict');
let reference;
for (const name of ['frozen','0045','chunked']) {
  const s = fs.readFileSync(__dirname+'/'+name+'.txt','utf8');
  const rows = [...s.matchAll(/^done=(\d+) .*?tokens=(\[.*\])/gm)];
  assert.equal(rows.length,32);
  const tokens = rows.map((m,i)=>{
    assert.equal(+m[1],i);
    const ids = JSON.parse(m[2]);
    assert.equal(ids.length,8);
    return ids;
  });
  reference ??= tokens;
  const diff = tokens.flatMap((ids,i)=>ids.some((x,j)=>x!==reference[i][j])?[i]:[]);
  console.log(name, rows.length, 'different IDs', diff);
  if(diff.length) process.exitCode=1;
}
