// Pin the token IDs and merges against the reference engine's vocabulary before reusing the chat wrapper.
const fs=require('fs'),assert=require('assert/strict');
const models=['models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf','models/Qwen3-0.6B-Q4_K_M.gguf'];
function vocab(f){
 const b=Buffer.alloc(8000000),fd=fs.openSync(f,'r');fs.readSync(fd,b);fs.closeSync(fd);
 return ['tokenizer.ggml.tokens','tokenizer.ggml.merges'].map(k=>{
   let i=b.indexOf(k)+k.length;assert.equal(b.readUInt32LE(i),9);assert.equal(b.readUInt32LE(i+4),8);
   const n=Number(b.readBigUInt64LE(i+8));i+=16;
   return Array.from({length:n},()=>{const len=Number(b.readBigUInt64LE(i));i+=8;assert(i+len<=b.length);const v=b.toString('utf8',i,i+len);i+=len;return v;});
 });
}
function tokenizer(){
 const [tokens,merges]=vocab(models[0]);
 const [other,otherMerges]=vocab(models[1]);
 assert.deepEqual(otherMerges,merges);
 assert.equal(merges.length,151387);assert.equal(tokens.length,151936);
 const ranks=new Map(merges.map((s,i)=>[s,256+i]));
 const bytes=new Map();
 for(let b=0;b<256;b++){
   const id=b>=33&&b<=126?b-33:b>=161&&b<=172?b-67:b>=174?b-68:b<=32?188+b:b<=160?221+b-127:255;
   bytes.set(tokens[id],b);
 }
 function prompt(q){
    const a=[...Buffer.from(q)].map(b=>b>=33&&b<=126?b-33:b>=161&&b<=172?b-67:b>=174?b-68:b<=32?188+b:b<=160?221+b-127:255);
    for(;;){
       let pos=0,best=Infinity;
       for(let i=1;i<a.length;i++){
          const id=ranks.get(tokens[a[i-1]]+' '+tokens[a[i]]);
          if(id<best){pos=i;best=id;}
       }
       if(!pos)break;
       a.splice(pos-1,2,best);
    }
    const ids=[151644,872,198,...a,151645,198,151644,77091,198];
    for(const i of ids)assert.equal(tokens[i],other[i]);
    return ids;
 }
 function decode(ids){
    const data=[];
    for(const id of ids){
       if(id===151645||id===151643)break;
       for(const c of tokens[id])data.push(bytes.get(c)??63);
    }
    return Buffer.from(data).toString('utf8');
 }
 return {prompt,decode};
}
function encode(file){
 const {prompt}=tokenizer();
 const questions=fs.readFileSync(file,'utf8').trim().split(/\r?\n/).slice(1).map(l=>l.split('\t')[6]);
 assert.equal(questions.length,32);
 return questions.map(q=>prompt(q).join(' ')).join('\n')+'\n';
}
module.exports={models,encode,tokenizer};
