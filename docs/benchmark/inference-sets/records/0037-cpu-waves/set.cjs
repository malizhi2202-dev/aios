// Hand-authored and ordered after the decoder was frozen. No random draw.
const fs=require('node:fs'),assert=require('node:assert/strict');
const cases=[
 [
  "算术",
  "63减去28，只写得数。",
  "35"
 ],
 [
  "排序",
  "请把4、9、2降序排列，用英文逗号隔开，只给结果。",
  "9,4,2"
 ],
 [
  "词义",
  "反义词填空，宽的反义词是？只填一个字。",
  "窄"
 ],
 [
  "文本",
  "What is the last letter of train? Reply with one lowercase letter.",
  "n"
 ],
 [
  "进制",
  "十六进制FF对应多少十进制？仅数字。",
  "255"
 ],
 [
  "指代",
  "周宁把书借给小石，谁是借入者？仅姓名。",
  "小石"
 ],
 [
  "复制",
  "原样输出产品号 KX-0097，不加其他内容。",
  "KX-0097"
 ],
 [
  "简算",
  "7×13 等于几？只写整数。",
  "91"
 ],
 [
  "天气",
  "用一句话解释露水为什么多在清晨出现。",
  null,
  "夜间降温，水汽凝结"
 ],
 [
  "收纳",
  "咋让抽屉里的充电线不再缠在一起？给个具体办法。",
  null,
  "具体分开固定线材"
 ],
 [
  "协作",
  "在群里提醒同事今晚九点前交周报，语气友好，限一句话。",
  null,
  "时间和周报要求"
 ],
 [
  "编程",
  "Explain why a loop needs a stop condition in one short sentence.",
  null,
  "避免无限执行"
 ],
 [
  "校园",
  "给校园旧物交换活动想一个不超过十个汉字的标题。只写标题。",
  null,
  "十字以内体现交换"
 ],
 [
  "科普",
  "用小朋友听得懂的话解释，为什么拍手时会有声音？一句就好。",
  null,
  "振动引起声音"
 ],
 [
  "翻译",
  "Translate “图书馆周一闭馆” into English. Give just the sentence.",
  null,
  "library closed Mondays"
 ],
 [
  "计划",
  "帮我在一小时里安排画画和散步，各分配多少分钟？只给一组方案。",
  null,
  "画画散步合计60"
 ],
 [
  "时间",
  "周二过八天是周几？只用周和一个汉字。",
  "周三"
 ],
 [
  "字母",
  "字符串 ABBAABAB 中 A 出现几次？只写数字。",
  "4"
 ],
 [
  "筛选",
  "车票上车站是青港，到达站是竹湾。我要在哪里下车？只写站名。",
  "竹湾"
 ],
 [
  "折扣",
  "标价80元，打七五折，实付多少元？只给数字。",
  "60"
 ],
 [
  "条件",
  "只有蓝色可以通行。黄车能通行吗？仅答能或不能。",
  "不能"
 ],
 [
  "单位",
  "半小时等于几秒？仅数字。",
  "1800"
 ],
 [
  "逻辑",
  "若所有甲都是乙，甲甲属于甲，甲甲属于乙吗？仅答是或否。",
  "是"
 ],
 [
  "统计",
  "5、9、1、6、8的中位数？仅数字。",
  "6"
 ],
 [
  "编程",
  "In Python, what is len([0, [], 4])? Only a digit.",
  "3"
 ],
 [
  "余数",
  "26除以7余几？仅数字。",
  "5"
 ],
 [
  "颜色",
  "碗是紫色的，杯子是白色的，勺子是银色的。只写杯子的颜色，两个汉字。",
  "白色"
 ],
 [
  "日历",
  "非闰年2月有几天？只写天数，不加单位。",
  "28"
 ],
 [
  "日期",
  "将2025年6月3日转成YYYY-MM-DD，仅日期。",
  "2025-06-03"
 ],
 [
  "英语",
  "Complete: Two ___ are sleeping. Use the plural of mouse. One word only.",
  "mice"
 ],
 [
  "区间",
  "从17号到23号，首尾都算有几天？只写数字。",
  "7"
 ],
 [
  "常识",
  "水结冰后是固态还是液态？只写两个字。",
  "固态"
 ]
];
module.exports=cases;
if(require.main===module){
 const dir=__dirname+'/../..';
 const seen=new Set();
 const norm=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{Z}\p{P}\s]/gu,'');
 for(const f of fs.readdirSync(dir).filter(f=>f.endsWith('.tsv'))){
  for(const l of fs.readFileSync(dir+'/'+f,'utf8').trim().split(/\r?\n/).slice(1))seen.add(norm(l.split('\t').at(-1)));
 }
 const lines=['#v3\twave37\tbatch,id,workspace,limit,style,scene,prompt'];
 cases.forEach(([scene,q,answer],id)=>{
   assert(!seen.has(norm(q))&&Buffer.byteLength(q)<=128,q);
   seen.add(norm(q));
   lines.push([Math.floor(id/8),id,id+1,answer?12:40,answer?'check':'open',scene,q].join('\t'));
 });
 fs.writeFileSync(dir+'/0037-wave37.tsv',lines.join('\n')+'\n',{flag:'wx'});
}
