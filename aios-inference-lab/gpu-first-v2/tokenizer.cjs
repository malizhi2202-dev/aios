'use strict';
const fs=require('node:fs');
module.exports=function tokenizer(root){
  const vocab = [], ranks = new Map();
  for (const line of fs.readFileSync(root+'/tiktoken.model','utf8').trim().split(/\r?\n/)) {
    const [b, id] = line.split(' ');
    vocab[id] = Buffer.from(b, 'base64');
    ranks.set(vocab[id].toString('latin1'), +id);
  }
  for (const [id,t] of Object.entries(JSON.parse(fs.readFileSync(root+'/tokenizer_config.json')).added_tokens_decoder))
    vocab[id] = Buffer.from(t.content);
  function encode(text) {
    const pieces = text.match(/'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu) || [];
    return pieces.flatMap(p => {
      const b = Buffer.from(p).toString('latin1');
      if (ranks.has(b)) return [ranks.get(b)];
      const a = b.split('');
      while (a.length>1) {
        let best=Infinity, at=-1;
        for(let j=1;j<a.length;j++){
          const rank=ranks.get(a[j-1]+a[j]);
          if(rank<best){best=rank;at=j-1}
        }
        if(at<0) break;
        a.splice(at,2,a[at]+a[at+1]);
      }
      return a.map(s=>ranks.get(s));
    });
  }
  const header = [248045,...encode('system\n'),...encode('Reasoning effort is set to off.'),248046,...encode('\n'),
    248045,...encode('user\n')];
  function chat(q) {
    return [...header,...encode(q),248046,...encode('\n'),248045,...encode('assistant\n'),248068,248069];
  }

  function decode(ids){
    return Buffer.concat(ids.filter(i=>i!==248046&&i!==248044).map(i=>{
      if(!vocab[i])throw Error('Missing token '+i);
      return vocab[i];
    })).toString('utf8');
  }
  return {chat,decode};
};
