// Predicted visits to compact 16x256 Q4 blocks from the recorded per-step position counts.
// Original fixed 4B layout only, no model-specific decisions in the run-time selector.
const table=new Map([...require('./bank.cjs').matchAll(/\(([0-9,]+)\)=>\[([0-9,]+)\]/g)].map(x=>[x[1],x[2].split(',').map(Number)]));
const matrices=[[4096,2560,36,false],[1024,2560,54,false],[2560,4096,36,false],[9728,2560,72,true],[2560,9728,18,true]];
function visits(n,w,shared,ffn){
 if(n<=8)return 1;
 if(!w)return ffn&&n<=32?Math.ceil(n/8):1;
 if(shared)return Math.ceil(n/(2*w));
 let cnt=0;
 while(n>0){n-=w===6&&n<=8?n:Math.min(n,w);cnt++;}
 return cnt;
}
module.exports=shape=>{
 const counts=[0,0],calls=[0,0];
 for(const [rows,cols,l,ffn] of matrices){
    const row=table.get([rows,cols,4].join(','));
    shape.forEach((steps,n)=>{
      if(!steps)return;
      const w=row[n];
      for(const share of [0,1])counts[share]+=steps*visits(n,w,share,ffn)*rows*cols*l/4096;
      if(w>0)calls[+ffn]+=steps*l;
    });
 }
 return {counts,calls,saved:100*(1-counts[1]/counts[0])};
};
