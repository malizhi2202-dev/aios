// Retrospective upper bound on repeated fixed-template work. No model execution.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
function profile(log) {
  const lines=fs.readFileSync(path.join(__dirname,log),'utf8').split(/\r?\n/);
  let prefix, n, repeated=0, elapsed=0, length=0, max=0, count=0;
  for(const line of lines) {
    if (line.startsWith('request=')) {
      const ids=JSON.parse(line.split('ids=')[1]);
      // End just before the first user token, including the user role newline.
      const start = ids.indexOf(248045,1);
      assert(start>0);
      assert.deepEqual(ids.slice(start,start+3),[248045,846,198]);
      const head=ids.slice(0,start+3);
      prefix??=head;
      assert.deepEqual(head,prefix);
      n=ids.length;
      length+=n;
      count++;
    } else if(line.startsWith('pos=')) {
      const [,i,ms]=line.match(/^pos=(\d+) ms=([.\d]+)/);
      if (count>1 && +i<prefix.length) repeated+=+ms;
    } else if(line.startsWith('done=')) {
      const [,out,ttft]=line.match(/ output=(\d+) stop=\w+ ttft=([.\d]+)/);
      max=Math.max(max,n+(+out)-1);
      elapsed+=+ttft;
    }
  }
  assert.equal(count,32);
  return {count,public_header_tokens:prefix.length,all_input_tokens:length,
    repeated_header_positions:prefix.length*(count-1),total_ttft_seconds:elapsed,
    repeated_header_seconds:repeated/1000,maximum_committed_positions:max,
    target_full_kv_bytes_fp32:max*10*2*512*4, target_recurrent_bytes_fp32:30*32*128*128*4};
}
console.log(JSON.stringify({control:profile('control.txt'),candidate:profile('candidate.txt')},null,2));
