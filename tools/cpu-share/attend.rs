// Split along the 8 KV heads, not the 32 query heads.
        let groups=count*8;
        for idx in groups*tid/nthreads..groups*(tid+1)/nthreads{
            let i=idx/8;
            let kv=(idx%8)*128;
            let start=i*Q+4*kv;
            let pos=positions.map_or(used+i,|p|p[i].pos);
            let query=&q_ro[start..start+512];
            // Each thread owns disjoint groups of 4 contiguous query heads.
            let dst=unsafe{core::slice::from_raw_parts_mut((attn_ptr as *mut f32).add(start),512)};
            dst.fill(0.);
            let mut scores=[[0.;CTX];4];
            let mut mx=[f32::NEG_INFINITY;4];
            let mut tmp=[0.;128];
            for j in 0..=pos{
                let slot=positions.map_or(j,|p|p[i].index(j));
                expand_shared(&cache_ro[slot][0][kv..kv+128],&mut tmp);
                for h in 0..4{
                    let v=dot128(&query[h*128..][..128],&tmp)*0.088388346;
                    scores[h][j]=v;
                    mx[h]=mx[h].max(v);
                }
            }
            let total:[f32;4]=core::array::from_fn(|h|softmax_exp_inplace(&mut scores[h][..=pos],mx[h]));
            for j in 0..=pos{
                let slot=positions.map_or(j,|p|p[i].index(j));
                expand_shared(&cache_ro[slot][1][kv..kv+128],&mut tmp);
                for h in 0..4{axpy128(&mut dst[h*128..][..128],scores[h][j],&tmp);}
            }
            for h in 0..4{scale128(&mut dst[h*128..][..128],1./total[h]);}
        }
