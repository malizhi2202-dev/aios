include!("cost_table.rs");

pub(crate) fn chain_on() -> bool { ARM.load(Ordering::Relaxed) }

#[derive(Clone,Copy,Default)]
pub(crate) struct Offer {
    pub slot:usize,
    pub old:usize,
    pub room:usize,
    cap:usize,
    scores:[i32;8],
    next:[u32;7],
}

// Estimate future passes avoided for each prefix of the nearest continuation.
// Never use an unverified position as an output or as a key for a new request.
pub(crate) fn offer(
    backend:&impl Projector, previous:Option<usize>, token:u32, slot:usize,
    old:usize, room:usize, misses:u8, stats:&mut Stats,
)->Offer{
    let mut opt=Offer{slot,old,room,..Offer::default()};
    let Some(row)=previous else {return opt;};
    let bank=BANK.get().unwrap();
    stats.opps+=1;
    let Some(bucket)=bank.buckets.get(&token) else{return opt;};
    let mut h=[0f32;2560];
    let start=Instant::now();
    backend.hidden_row(row,&mut h);
    stats.copy_ns+=start.elapsed().as_nanos() as u64;
    stats.reads+=1;
    let bits=bits(&bank.heads.features(&h));
    let mut near=[(usize::MAX,0usize);5];
    for &id in bucket {
        let v=&bank.heads.keys[id].bits;
        let d:usize=(0..WORDS).map(|j|(v[j]^bits[j]).count_ones() as usize).sum();
        if d>=near[4].0 {continue}
        let p=near.partition_point(|entry|entry.0<=d);
        near.copy_within(p..4,p+1);
        near[p]=(d,id);
    }
    let (distance,id)=near[0];
    let next=&bank.records[id][1..8];
    let same=WORDS*64-distance;
    let supported=near[1..].iter().any(|&(d,j)|d<=distance+48 && bank.records[j][1]==next[0]);
    // Ignore very weak records and back off after repeated misses.
    if same<768 || (same<896 && !supported) || (misses>=2 && same<948){return opt;}
    let band=BANDS.partition_point(|&b|b<=same)-1;
    opt.scores=VALUE[2*band+usize::from(supported)];
    opt.cap=next.iter().take_while(|&&id|id<151643).count().min(room).min(bank.cap);
    if misses>=2 && same<1024 {opt.cap=opt.cap.min(2);}
    opt.next.copy_from_slice(next);
    opt
}

#[derive(Clone,Copy)]
struct State {value:i32, lens:[u8;8]}

// At most eight active CPU lanes. Keep ordinary forecast slots and choose the
// combination of extra lengths with the largest estimated batch saving.
pub(crate) fn choose(offers:&[Offer], active:usize, used:usize)->[u8;8]{
    assert!(active>0 && active<=used && used<=8 && offers.len()<=active);
    let spare=8-used;
    let longest=offers.iter().map(|v|v.room).max().unwrap_or(0);
    let no=State{value:i32::MIN,lens:[0;8]};
    let mut dp=[no;9];
    dp[0].value=0;
    for (idx,o) in offers.iter().enumerate(){
        let mut next=dp; // skip this record
        for (extra,p) in dp.iter().enumerate().take(spare+1){
            if p.value==i32::MIN {continue}
            for k in 1..=o.cap.min(o.old+spare-extra) {
                let j=extra+k.saturating_sub(o.old);
                // Reserve a baseline value for the ordinary draft being displaced.
                let raw=o.scores[k]-if o.old>0 {200} else {95};
                if raw<=0 {continue}
                let score=p.value+if o.room*2<longest {raw/2} else {raw};
                if score>next[j].value {
                    next[j]=*p;
                    next[j].value=score;
                    next[j].lens[idx]=k as u8;
                }
            }
        }
        dp=next;
    }
    let mut winner=dp[0];
    for (j,p) in dp.iter().enumerate().take(spare+1).skip(1){
        if p.value<=0{continue}
        // Avoid using measured speedups between adjacent widths as free credit.
        let cost=(WIDTH_US[used+j]-WIDTH_US[used]).max(0)*1000/WIDTH_US[used];
        let net=p.value-(active as i32)*cost-10*j as i32;
        if net>winner.value {winner=*p;winner.value=net;}
    }
    winner.lens
}

pub(crate) fn apply(o:&Offer,used:usize,dst:&mut [u32],stats:&mut Stats)->Attempt{
    assert!(used>0 && used<=o.cap && used<=o.room);
    let before=core::array::from_fn(|i|if i<o.old{dst[i]}else{NONE});
    stats.hints+=1;
    stats.offered+=used;
    stats.changed+=usize::from(before[0]!=o.next[0]);
    stats.twos+=usize::from(used>=2);
    stats.extra+=used.saturating_sub(o.old);
    stats.depths[used]+=1;
    dst[..used].copy_from_slice(&o.next[..used]);
    Attempt{before,used}
}
#[cfg(test)]
mod chain_tests{
    use super::*;
    #[test]
    fn best_total_can_skip_the_best_first_token(){
        let mut a=Offer{room:7,cap:2,..Offer::default()};
        a.scores[1]=410;a.scores[2]=1100;
        let mut b=a;b.scores[1]=500;b.scores[2]=510;
        let mut offers=[Offer::default();6];offers[0]=a;offers[1]=b;
        let choice=choose(&offers,6,6);
        assert_eq!(&choice[..2],&[2,0]);
    }
    #[test]
    fn full_batches_and_weak_profiles_do_not_expand(){
        let x=Offer{room:7,cap:7,scores:[1000;8],..Offer::default()};
        assert_eq!(choose(&[x;8],8,8),[0;8]);
        let y=Offer{old:2,scores:[180;8],..x};
        assert_eq!(choose(&[y],1,3),[0;8]);
    }
    #[test]
    fn bound_all_widths_and_preserve_old_columns(){
        for active in 1..=8{
            for old in 0..=(8-active)/active{
                let o=Offer{old,room:7,cap:7,scores:[0,250,500,650,680,710,720,740],..Offer::default()};
                let lens=choose(&[o;8][..active],active,active*(1+old));
                assert!(active+lens[..active].iter().map(|&k|old.max(k as usize)).sum::<usize>()<=8);
            }
        }
    }
}
