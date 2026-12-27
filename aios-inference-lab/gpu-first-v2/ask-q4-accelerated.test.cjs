'use strict';
const test=require('node:test'),assert=require('node:assert/strict');
const {planSession,verifySession}=require('./ask-q4-accelerated.cjs');
const {layout,inspect}=require('./q4-accelerated/build.cjs');
const batch=(n,policy,limit=14)=>({prompts:Array.from({length:n},(_,i)=>'请写下数字 '+i),limit,policy});
const plan=(batches,env={})=>planSession(batches,env,21*2**30);
test('select the self-developed full Q4 engine and preserve independent input lengths',()=>{
 for(const w of [1,2,4,8,16]){
  const caps=Array.from({length:w},(_,j)=>j+1);
  const p=plan([batch(w,undefined,caps)]);
  assert.equal(p.exe,layout().dir+'/aios-v2.exe');
  assert.equal(p.args[0],'output/qwen4-q4-v1');
  assert.equal(p.args[5],String(w));
  assert.equal(p.args[6],'0');
  assert.equal(p.helpers,w===1?0:13);
  assert.deepEqual(p.parts[0].requests.map(x=>x.cap),caps);
  assert.equal(p.input.trim().split('\n').length,w);
  assert.equal(p.parts[0].floor,2);
 }
});
test('explicit controls and equal-width sessions',()=>{
 assert.equal(plan([batch(1)],{AIOS_V2_Q4_ASSIST:'on'}).helpers,13);
 assert.equal(plan([batch(16,'off')]).helpers,0);
 assert.equal(plan([batch(2,'wide')]).helpers,0);
 const p=plan(['off','auto','on','wide'].map(s=>batch(2,s)));
 assert.equal(p.args.at(-1),'0231');
 assert.deepEqual(p.parts.map(x=>x.floor),[17,2,1,4]);
 assert.throws(()=>verifySession('',p,120),/Missing or extra/);
 assert.throws(()=>inspect('output/other-device'),/does not match/);
});
test('reject invalid sessions before accessing device memory',()=>{
 for(const b of [[],[batch(3)],[batch(2,'cpu')],[batch(2),batch(4)],[batch(1,'auto',0)],[batch(1,'on',128)],
  [batch(2,'auto',[13])],[{prompts:['  '],limit:4}],Array(193).fill(batch(1))])assert.throws(()=>plan(b));
 assert.throws(()=>planSession([batch(1)],{},216*40*1769472+3*2**30),/Insufficient/);
 assert.throws(()=>plan([batch(2)],{AIOS_V2_Q4_AUDIT:'0'}),/audit/);
 assert.throws(()=>plan([batch(1)],{AIOS_BATCH_HOST_SLOTS:'144'}),/216/);
});
