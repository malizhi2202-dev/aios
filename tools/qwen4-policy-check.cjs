// Inspect the automatic decoder's exploration and retention phases.
// Run after qwen4-summary.cjs has validated all positions and bonus tokens.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const lines = fs.readFileSync(process.argv[2], 'utf8').trim().split(/\r?\n/);
const fields = s => Object.fromEntries(Array.from(s.matchAll(/(\w+)=([^ ]+)/g),
  ([,k,v])=>[k,isNaN(+v)?v:+v]));
const header = fields(lines[0]);
assert.equal(header.auto,'true');
const native = header.mtp === 'true';
const modes = native ? ['Native','Plain'] : ['Plain'];
if (header.guide_classes) modes.push('Joint');
if (native && header.vnni_rows) modes.push('Packed');
if (native && header.cap>=8) modes.push('Shared');
if (native) modes.push('Chain');
if (native && header.guide_classes && header.vnni_rows && header.cap>=8) modes.push('Combined');

function counter() {
  return {calls:0,confirmed:0,ms:0,wait:0,drafts:0,accepted:0,shared:0};
}
function add(c,s) {
  c.calls++;
  c.confirmed+=1+s.accepted;
  c.ms+=s.ms;
  c.wait+=s.wait_ms;
  c.drafts+=s.attempted;
  c.accepted+=s.accepted;
  c.shared+=s.shared;
}
function report(c) {
  return {...c,msPerToken:c.confirmed?c.ms/c.confirmed:null};
}

const block=header.block??3, probe=modes.length*block*(header.passes??4), hold=header.hold??192;
const start=header.cursor??0;
assert(start>=0 && start<probe+hold);
let pending;
const epochs=[];
let phase, winner=header.initial??modes[0], changes=0, completed=0, eligible=0;
let normal=counter(), testing=counter(), retained=counter();
let nextDepth, attempts=0;
const review={up:0,down:0,extended:0,shortened:0};
for (const line of lines) {
  if (line.startsWith('tuner_keys=') && line.includes('winner=')) {
    const r=fields(line);
    assert.equal(r.epochs,completed);
    // The winner is logged once per request, possibly right after a probe.
    if (pending) {
      pending.winner=r.winner;
      pending=null;
      if(winner!==r.winner) changes++;
      winner=r.winner;
    }
    assert.equal(r.winner,winner);
    assert.equal(r.changes,changes);
  }
  if (!line.startsWith('pos=')) continue;
  const s=fields(line);
  if (s.bonus || s.cached || s.policy==='Fixed') continue;
  const cursor=(start+eligible++)%(probe+hold);
  if(s.probing!==undefined) assert.equal(s.probing,Number(cursor<probe));
  if (header.fast!==undefined) {
    const chain=Number(['Chain','Combined'].includes(s.policy));
    const tracking=header.fast==='true' && cursor>=probe && s.policy!=='Plain';
    if(!tracking) { nextDepth=undefined; attempts=0; }
    assert.equal(s.extend,nextDepth??chain);
    assert(s.extend || s.attempted<=1);
    assert([-1,0,1].includes(s.shift) && [0,1].includes(s.extend+s.shift));
    if(tracking && s.attempted) attempts++;
    if(s.shift) {
      assert(tracking && s.attempted && attempts%8===0);
      if(s.shift>0) review.up++; else review.down++;
    }
    if(tracking) {
      nextDepth=s.extend+s.shift;
      if(s.extend>chain) review.extended++;
      if(s.extend<chain) review.shortened++;
    }
  }
  if(!phase || cursor===0) {
    phase={probes:Object.fromEntries(modes.map(m=>[m,counter()])),hold:counter()};
    if(cursor>=probe) phase.winner=winner;
    epochs.push(phase);
  }
  add(normal,s);
  if (cursor<probe) {
    const b=Math.floor(cursor/block);
    const i=b%modes.length;
    const expected=modes[Math.floor(b/modes.length)%2 ? modes.length-1-i : i];
    assert.equal(s.policy,expected);
    add(phase.probes[s.policy],s);
    add(testing,s);
    if (cursor+1===probe) {completed++;pending=phase;}
  } else {
    phase.used ??= s.policy;
    assert.equal(s.policy,phase.used);
    add(phase.hold,s);
    add(retained,s);
  }
}
for (const e of epochs) {
  if(e.used) assert.equal(e.winner,e.used);
  if(e.winner) assert(modes.includes(e.winner));
  e.probes=Object.fromEntries(modes.map(m=>[m,report(e.probes[m])]));
  e.hold=report(e.hold);
}
console.log(JSON.stringify({modes,start,completed,changes,...(header.fast!==undefined?{review}:{}),eligible:report(normal),
  testing:report(testing),retained:report(retained),epochs},
  (_,v)=>typeof v==='number'?+v.toFixed(4):v,2));
