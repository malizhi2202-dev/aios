// Derive variants from the frozen CPU source to keep the SIMD store,
// final scaling and top-1 tie rules identical to the existing kernels.
exports.blocked=(extract,k)=>{
 const name='cache'+k;
 const dot=Array.from({length:k},(_,i)=>'                '+(i+1)+' => q4_group_n::<'+(i+1)+'>(group,&core::array::from_fn(|t| &part[t])),').join('\n');
 const group=extract('q4_group_wide',name).split('let batch =')[0]+
 'for (b,part) in acts.chunks('+k+').enumerate(){\n'+
 '        let dst=&mut tot[b*'+k+'..b*'+k+'+part.len()];\n'+
 '        unsafe { match part.len(){\n'+dot.replace(/=> (.*),/g,'=> dst.copy_from_slice(&$1),')+
 '\n                _=>unreachable!(),\n        }}\n    }\n}\n';
 return group+['run_q4_wide','run_swiglu_wide'].map(n=>extract(n,n+k).replaceAll('q4_group_wide',name)).join('\n')+'\n';
};
exports.wide=(extract,src,dst,k)=>{
 let body=extract(src,dst);
 const i=body.indexOf('let sb = half * 8 + sub;'),j=body.indexOf('let p_base = sub * 8;',i);
 const a=body.indexOf('let a = _mm512_add_epi32(',j),b=body.indexOf('lo64[idx] =',a);
 if(!(i>0&&j>i&&a>j&&b>a))throw Error(src);
 // Scale each of the four sets once per 16 rows. A single accumulator
 // per token now suffices, allowing larger inner tiles without spilling.
 const scalings=[0,1,2,3].map(n=>'let s'+n+'=_mm512_mask_blend_epi16(0xaaaaaaaa,s'+n+',_mm512_slli_epi32::<16>(s'+n+'));').join('\n');
 const weights=[0,1,2,3].map(n=>'w'+n+'[p]=_mm512_mullo_epi16(w'+n+'[p],s'+n+');').join('\n');
 body=body.slice(0,j)+scalings+'\nfor p in 0..8{\n'+weights+'\n}\n'+body.slice(j,a)+'let sum32=g0[t];\n'+body.slice(b);
 return body.replace(/let mut g[123] = \[_mm512_setzero_si512\(\); \$n\];/g,'').replace(/g[123]\[t\]/g,'g0[t]')
 .replace('6.. => inner!(6),',k+'.. => inner!('+k+'),\n                            6.. => inner!(6),')+'\n';
};
