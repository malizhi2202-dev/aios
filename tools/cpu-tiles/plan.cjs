const arms=['main','route','off','att','ffn','shape','learn','share','joint'];
const a=[0,1,5,6,8,7,2,3,4],b=[7,4,6,2,0,3,8,1,5];
const rotations=[a,b,[...a].reverse(),[...b].reverse()];
const commands=k=>['warm 8 8','set 1 32','set 4 32','set 8 160',...(k==='main'?[]:['set 48 160','set 64 160'])];
const plan=rotations.flatMap((r,round)=>r.map(i=>({arm:arms[i],round,commands:commands(arms[i])})));
const small=['off','shape','learn','share','joint'];
const seq=[0,1,2,3,4];
const transfer=[seq,[...seq].reverse()].flatMap((r,round)=>r.map(i=>({arm:small[i],round,commands:['warm 8 8','set 1 32','set 8 32','set 48 96','set 64 96']})));
module.exports={arms,rotations,plan,small,transfer};
