const fs=require('node:fs'), assert=require('node:assert/strict'), {execFileSync}=require('node:child_process');
const root=__dirname+'/', bank=root+'../../';
const read=f=>fs.readFileSync(f,'utf8').trimEnd().split(/\r?\n/);
const normalize=q=>q.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]/gu,'');
const seen=new Set();
for(const name of fs.readdirSync(bank).filter(f=>/^\d{4}-.*\.tsv$/.test(f)&&Number(f.slice(0,4))<81)){
 for(const l of read(bank+name).slice(1))seen.add(normalize(l.split('\t').at(-1)));
}
for(const p of ['../0069-q8-mixed/mixed.tsv','../0071-q8-phase/mixed.tsv','../0072-q8-length/mixed.tsv','../0073-q8-draft/mixed.tsv','../0074-q8-moe/mixed.tsv','../0075-q8-hits/mixed.tsv','../0076-q8-slots/mixed.tsv','../0077-q8-stage/mixed.tsv','../0078-q8-timing/mixed.tsv','../0079-q8-undo/mixed.tsv','../0080-q8-reuse/mixed.tsv']){
 for(const l of read(root+p).slice(1))seen.add(normalize(l.split('\t').at(-1)));
}

const [head,...input]=read(bank+'0081-combined81.tsv');
assert.equal(input.length,32);
const long={
  "展览": "为刺绣展设计六块展签，每块介绍一种针法、作品和互动问题，共五百字。",
  "家居": "写五百字改造方案，比较三种小户型鞋架布局，列出尺寸、采光和通行检查表。",
  "环保": "社区收来五百个玻璃瓶，写两套再利用计划，各列材料、工序、预算和验收办法。",
  "教学": "写一节纸牌概率课的完整教案，含师生对话、三次实验和五道附解析的练习。",
  "格式转换": "写完整 Python 程序将地址 CSV 转为分省 JSON，处理引号和缺列，附数据和测试。",
  "摄影": "写五百字夜景摄影实战教程，分车流、星空和街头人像讲快门选择及失败补救。",
  "数据库": "用学生选课系统讲索引，写完整建表和插入语句，逐步比较三种查询的执行计划。",
  "时间管理": "写一周晚间写作训练手册，每晚九十分钟，逐日列目标、休息、练习、复盘和补救。"
};
let n=0;
const rows=input.map((l,i)=>{
 const a=l.split('\t');assert.equal(a.length,7);assert.equal(+a[1],i);
 a[3]='16';
 if(a[4]==='long'){a[3]=String(n++%2?256:128);a[6]=long[a[5]]}
 assert.ok(a[6]&&Buffer.byteLength(a[6])<=128,a[6]);
 const key=normalize(a[6]);assert.ok(!seen.has(key),a[6]);seen.add(key);
 return a.join('\t');
});

assert.equal(n,8);
fs.writeFileSync(root+'mixed.tsv',[head,...rows].join('\n')+'\n',{flag:'wx'});
const tags=["q8-k42s96-mixed-off1","q8-k42rs96-mixed-recycle1","q8-k42xs96-mixed-quad1","q8-k42rxs96-mixed-both1","q8-k42rxs96-mixed-both2","q8-k42xs96-mixed-quad2","q8-k42rs96-mixed-recycle2","q8-k42s96-mixed-off2"];
for(const [i,tag] of tags.entries()){
 execFileSync(process.execPath,[root+'run.cjs',tag],{stdio:'inherit'});
 const group=JSON.parse(execFileSync(process.execPath,[root+'check.cjs',...tags.slice(0,i+1)],{encoding:'utf8',maxBuffer:8<<20}));
 fs.writeFileSync(root+'round'+(i+1)+'.json',JSON.stringify(group,null,2)+'\n',{flag:'wx'});
 const r=group.at(-1);
 console.log({tag,decode:r.decode,gen:r.gen,cpu:r.cpu,misses:r.misses});
}
