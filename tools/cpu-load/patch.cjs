const fs=require('node:fs'),assert=require('node:assert/strict');
const run=process.argv[2]||'cpu-load';
assert(/^[\w-]+$/.test(run));
const root='output/'+run,src=root+'/bench-src/';
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n');
const rows=read(root+'/width.tsv').trim().split('\n').slice(1).map(l=>l.split('\t'));
assert.equal(rows.length,32);
const cost=Array(65).fill(0);
for(const n of new Set(rows.map(r=>+r[2]))){
 const times=rows.filter(r=>+r[2]===n).flatMap(r=>JSON.parse(r[3])).sort((a,b)=>a-b);
 assert.equal(times.length,16);cost[n]=Math.round((times[7]+times[8])/2);
}
const table=read(src+'src/cost_table.rs');
const prior=JSON.parse(table.split(' = ')[1].split(';')[0]);
for(let j=0;j<=8;j++)cost[j]=prior[j];
for(let j=9;j<=64;j++)if(!cost[j]){
 let end=j;while(!cost[end]&&end<=64)end++;
 assert(end<=64);cost[j]=Math.round(cost[j-1]+(cost[end]-cost[j-1])/(end-j+1));
}
fs.writeFileSync(src+'src/cost_table.rs','const WIDTH_US: [i32;65] = '+JSON.stringify(cost)+';\n'+table.slice(table.indexOf('const BANDS')));
fs.writeFileSync(root+'/prices.json',JSON.stringify(cost)+'\n',{flag:'wx'});
function patch(file,changes){
 const f=src+'src/'+file+'.rs';let s=read(f);
 for(const [a,b] of changes){assert.equal(s.split(a).length,2,a);s=s.replace(a,()=>b)}
 fs.writeFileSync(f,s);
}
patch('look',[
 ['lens:[u8;8]','lens:[u8;64]'],['lens:[0;8]','lens:[0;64]'],['let mut dp=[no;9]','let mut dp=[no;65]'],
 ['// At most eight active CPU lanes.', '// At most 64 active CPU lanes.'],
 ['    assert!(active>0 && active<=used && used<=8 && offers.len()<=active);\n    let spare=8-used;',
 `    choose_load(offers,active,used,8,7,true)[..8].try_into().unwrap()
}
pub(crate) fn choose_load(offers:&[Offer],active:usize,used:usize,width:usize,depth:usize,priced:bool)->[u8;64]{
    assert!(active>0 && active<=used && used<=width && width<=64 && depth<=7 && offers.len()<=active);
    let spare=width-used;`],
 ['o.cap.min(o.old+spare-extra)','o.cap.min(depth).min(o.old+spare-extra)'],
 ['let net=p.value-(active as i32)*cost-10*j as i32;', 'let net=p.value-if priced {(active as i32)*cost+10*j as i32} else {0};'],
 ['    fn best_total_can_skip_the_best_first_token(){',`    fn wide_budget(){
        let o=Offer{room:7,cap:7,scores:[0,400,570,710,740,800,850,860],..Offer::default()};
        for n in [8,12,16,24,32,48,64]{
            for w in n..=64{
                for d in [1,3,7]{
                    for priced in [false,true]{
                        let lens=choose_load(&[o;64][..n],n,n,w,d,priced);
                        assert!(lens[n..].iter().all(|&k|k==0));
                        assert!(lens.iter().all(|&k| k as usize<=d));
                        assert!(n+lens.iter().map(|&k|k as usize).sum::<usize>()<=w);
                    }
                }
            }
        }
    }
    #[test]
    fn best_total_can_skip_the_best_first_token(){`]
]);
patch('service',[
 ['    pub decode_cap:usize,','    pub decode_cap:usize,\n    pub priced:bool,\n    pub depth:usize,'],
 ['            decode_cap:B,','            decode_cap:B,\n            priced:true,\n            depth:7,'],
 ['// Keep the existing higher-priority drafts.',`        if !wide && self.depth < 7 {
            for n in &mut counts {*n=(*n).min(self.depth);}
        }
// Keep the existing higher-priority drafts.`],
 ['if used<=8 {','let width=self.decode_cap.max(active);\nif self.depth>0 && used<=width {'],
 ['[super::look::Offer::default();8]','[super::look::Offer::default();64]'],
 ['(used==8 && counts[i]==0)','(used==width && counts[i]==0)'],
 ['super::look::choose(&offers[..n],active,used)','super::look::choose_load(&offers[..n],active,used,width,self.depth,self.priced)'],
 ['        share_budget(&mut counts, budget);',`        share_budget(&mut counts, budget);
        if !wide && !backend.device_prefill() {
            assert!(required_heads+counts.iter().sum::<usize>()<=self.decode_cap.max(active));
            assert!(counts.iter().all(|&k|k<=self.depth));
        }`]
]);
fs.copyFileSync(__dirname+'/load.rs',src+'examples/load.rs');
