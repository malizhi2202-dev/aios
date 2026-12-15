#![cfg(target_arch="x86_64")]
#[path="../user/qwen/mod.rs"]
#[allow(dead_code)]
mod qwen;

#[test]
fn draft_only_copies_matching_history_and_stops_at_suffix() {
    let mut d=[0;3];
    assert_eq!(qwen::draft(&[1,2,3,4,5,1,2,3],&mut d),2);
    assert_eq!(d[..2],[4,5]);
    assert_eq!(qwen::draft(&[1,2,3,4,1,2,9],&mut d),0);
    assert_eq!(qwen::draft(&[1,2,3,151645,1,2,3],&mut d),0);
}

