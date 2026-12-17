// A second root proposal comes exclusively from this request.
pub(super) fn sibling(&self, tokens:&[u32], primary:u32)->Option<u32>{
    let good=|v:u32| v<151643 && v!=primary;
    if self.len>0 && good(self.tail[0]){return Some(self.tail[0])}
    let prev=*tokens.last()?;
    let (k,v)=self.transitions[self.slot(prev)];
    if k==prev && good(v){return Some(v)}
    for p in (0..tokens.len()-1).rev(){
        if tokens[p]==prev && good(tokens[p+1]){return Some(tokens[p+1])}
    }
    self.tail[..self.len].iter().copied().skip(1).find(|&v|good(v))
}
