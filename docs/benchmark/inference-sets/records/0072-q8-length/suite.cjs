const fs=require('node:fs'), assert=require('node:assert/strict'), {execFileSync}=require('node:child_process');
const root=__dirname+'/', bank=root+'../../';
const read=f=>fs.readFileSync(f,'utf8').trimEnd().split(/\r?\n/);
const normalize=q=>q.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]/gu,'');
const seen=new Set();
for(const name of fs.readdirSync(bank).filter(f=>/^\d{4}-.*\.tsv$/.test(f)&&Number(f.slice(0,4))<72)){
 for(const l of read(bank+name).slice(1))seen.add(normalize(l.split('\t').at(-1)));
}
for(const p of ['../0069-q8-mixed/mixed.tsv','../0071-q8-phase/mixed.tsv']){
 for(const l of read(root+p).slice(1))seen.add(normalize(l.split('\t').at(-1)));
}
const long={
 '格式转换':'把带缺失日期的订单表转成分组 JSON，写完整 Python 实例，含样例数据和测试。',
 '网络':'写一篇五百字教程，按浏览器访问网站的顺序，解释三种缓存的用途、失效和排查。',
 '阅读':'以侦探小说的不可靠叙述为主题，设计三轮读书会活动，每轮给出例子和追问。',
 '文案':'起草一份校园运动会志愿者招募及培训方案，列出岗位、排班、应急和交接，约五百字。',
 '面试':'模拟两轮实习面试，用筹办社团义卖的经历说明如何化解冲突，每轮附点评和改进建议。',
 '家居':'给两人居家办公的客厅设计三种书桌布局，逐一比较采光、通道和噪音，写五百字。',
 '科普':'用水雾和彩虹做一堂小学科学课，列出材料、演示步骤和四个互动问答，写成逐字稿。',
 '摄影':'按蓝调时刻、入夜和深夜写三段城市摄影指南，逐段解释构图、曝光和失败案例。',
};
let n=0;
const [head,...input]=read(bank+'0072-length72.tsv');
assert.equal(input.length,32);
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
const tags=['q8-k42s96-mixed-off1','q8-k42fs96-mixed-decode1','q8-k42fs96-mixed-decode2','q8-k42s96-mixed-off2'];
for(const [i,tag] of tags.entries()){
 execFileSync(process.execPath,[root+'run.cjs',tag],{stdio:'inherit'});
 const group=JSON.parse(execFileSync(process.execPath,[root+'check.cjs',...tags.slice(0,i+1)],{encoding:'utf8'}));
 fs.writeFileSync(root+'round'+(i+1)+'.json',JSON.stringify(group,null,2)+'\n',{flag:'wx'});
 const r=group.at(-1);
 console.log({tag,decode:r.decode,gen:r.gen,cpu:r.cpu,callbacks:r.coldJobs});
}
