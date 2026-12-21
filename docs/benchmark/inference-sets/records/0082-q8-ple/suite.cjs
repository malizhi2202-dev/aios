const fs=require('node:fs'), assert=require('node:assert/strict'), {execFileSync}=require('node:child_process');
const root=__dirname+'/', bank=root+'../../';
const read=f=>fs.readFileSync(f,'utf8').trimEnd().split(/\r?\n/);
const normalize=q=>q.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]/gu,'');
const seen=new Set();
for(const name of fs.readdirSync(bank).filter(f=>/^\d{4}-.*\.tsv$/.test(f)&&Number(f.slice(0,4))<82)){
 for(const l of read(bank+name).slice(1))seen.add(normalize(l.split('\t').at(-1)));
}
for(const p of ['../0069-q8-mixed/mixed.tsv','../0071-q8-phase/mixed.tsv','../0072-q8-length/mixed.tsv','../0073-q8-draft/mixed.tsv','../0074-q8-moe/mixed.tsv','../0075-q8-hits/mixed.tsv','../0076-q8-slots/mixed.tsv','../0077-q8-stage/mixed.tsv','../0078-q8-timing/mixed.tsv','../0079-q8-undo/mixed.tsv','../0080-q8-reuse/mixed.tsv','../0081-q8-combined/mixed.tsv']){
 for(const l of read(root+p).slice(1))seen.add(normalize(l.split('\t').at(-1)));
}

const [head,...input]=read(bank+'0082-ple82.tsv');
assert.equal(input.length,32);
const long={
  "语言学习": "写六段英语问路对话，逐句翻译，解释每段的礼貌用语并设计替换练习，约五百字。",
  "数据库": "为图书借还系统写完整的建表和样例数据，用事务演示借书、归还和超额回滚。",
  "出行": "写五百字三日海岛步行指南，每天列路线、补给点、预算和雨天备选行程。",
  "数据分析": "写完整 Python 程序分析每小时客流，补齐缺失值，按周分组，附示例和三项测试。",
  "产品设计": "为盲人设计一款厨房计时器，写五百字需求书，列操作流程、误触处理和验收步骤。",
  "声音": "写五百字播客录音指南，比较卧室、街头和剧场的布麦方式、噪声排查和试听方法。",
  "客服": "写五组网店退换货客服对话，涵盖尺码、色差、漏件、运输破损和超时，各一百字。",
  "社区": "写五百字社区旧书交换节方案，列场地布置、志愿者分工、登记规则和应急预案。"
};
let n=0;
const rows=input.map((l,i)=>{
 const a=l.split('\t');assert.equal(a.length,7);assert.equal(+a[1],i);
 a[3]='16';
 if(a[4]==='long'){n++;a[3]='256';a[6]=long[a[5]]}
 assert.ok(a[6]&&Buffer.byteLength(a[6])<=128,a[6]);
 const key=normalize(a[6]);assert.ok(!seen.has(key),a[6]);seen.add(key);
 return a.join('\t');
});

assert.equal(n,8);
fs.writeFileSync(root+'mixed.tsv',[head,...rows].join('\n')+'\n',{flag:'wx'});
const tags=["q8-k42s96-mixed-off1","q8-k42xs96-mixed-quad1","q8-k42xs96-mixed-quad2","q8-k42s96-mixed-off2"];
for(const [i,tag] of tags.entries()){
 execFileSync(process.execPath,[root+'run.cjs',tag],{stdio:'inherit'});
 const group=JSON.parse(execFileSync(process.execPath,[root+'check.cjs',...tags.slice(0,i+1)],{encoding:'utf8',maxBuffer:8<<20}));
 fs.writeFileSync(root+'round'+(i+1)+'.json',JSON.stringify(group,null,2)+'\n',{flag:'wx'});
 const r=group.at(-1);
 console.log({tag,decode:r.decode,gen:r.gen,cpu:r.cpu,misses:r.misses});
}
