// Frozen workload. No generated response is consulted when assigning a limit.
const fs=require('node:fs'),assert=require('node:assert/strict'),dir=__dirname+'/';
const long={
  '文化':'为交换生写一篇春节讲稿，按时间介绍三种习俗和寓意，每段配互动问题，约四百字。',
  '格式转换':'写一份完整教程，用 Python 将含多种日期格式的 CSV 转成 JSON，附输入、代码、输出和异常处理。',
  '展览':'为木雕展写四段语音导览，依次讲选材、起稿、雕刻和打磨，每段约百字并配一个观察任务。',
  '客服':'写一份配件缺失的客服处理手册，包括首轮回复、信息核对、补寄和回访，每步附对话示例。',
  '信息整理':'把一百份家庭食谱整理成可检索的资料库，详细说明字段、分类、查重和三次查找示例。',
  '天文':'为天文社写一篇四百字科普稿，比较金星和地球的大气、温度和自转，附两个课堂互动问题。',
  '产品设计':'为低视力用户重设计手机词典，详述查词、读音、收藏各环节的障碍、解决方案和验收方法。',
  '家居':'给小户型客厅设计三种沙发布局，逐一说明采光、动线、收纳和取舍，再给出选择步骤。'
};
const read=p=>fs.readFileSync(p,'utf8').trimEnd().split(/\r?\n/);
const root=dir+'../../',normalize=q=>q.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]/gu,'');
const seen=new Set();
for(const p of fs.readdirSync(root).filter(n=>/^\d{4}-.*\.tsv$/.test(n)&&+n.slice(0,4)<69)){
  for(const row of read(root+p).slice(1))seen.add(normalize(row.split('\t').at(-1)));
}
const [head,...raw]=read(root+'0069-mix69.tsv');
assert.equal(raw.length,32);
const rows=raw.map((s,id)=>{
  const a=s.split('\t');assert.equal(a.length,7);assert.equal(+a[1],id);
  const extended=a[4]==='long';
  a[3]=extended?'256':'16';if(extended)a[6]=long[a[5]];
  assert.ok(a[6]&&Buffer.byteLength(a[6])<=128,a[6]);
  const key=normalize(a[6]);assert.ok(!seen.has(key),a[6]);seen.add(key);
  return a;
});
function save(name,ordered){
 const lines=ordered.map((r,i)=>[Math.floor(i/8),...r.slice(1)].join('\t'));
 fs.writeFileSync(dir+name+'.tsv',[head,...lines].join('\n')+'\n',{flag:'wx'});
}
for(let i=0;i<32;i+=8)assert.equal(rows.slice(i,i+8).filter(a=>a[3]==='256').length,2);
save('mixed',rows);
save('grouped',rows.slice().sort((a,b)=>+a[3]-b[3]));
console.log('32 unique prompts, 24 x 16 and 8 x 256, grouped by cap only');
