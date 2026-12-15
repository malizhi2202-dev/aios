//! Conditional character model, integer-only inference. Generated text has no command path.
#[cfg(not(guest_qwen))]
include!("dialog_alphabet.rs");
#[cfg(not(guest_qwen))]
const N:usize=384;
#[cfg(not(guest_qwen))]
const D:usize=48;
#[cfg(not(guest_qwen))]
const P:usize=48;
#[cfg(not(guest_qwen))]
static WEIGHTS:&[u8;(N+2*V+P)*D]=include_bytes!("dialog.i8");

#[cfg(not(guest_qwen))]
fn add(acc:&mut [i32;D],row:usize){
    for (a,&b) in acc.iter_mut().zip(&WEIGHTS[row*D..][..D]){*a+=b as i8 as i32;}
}
#[cfg(not(guest_qwen))]
fn encode(text:&str)->[i32;D]{
    let mut sum=[0;D];
    let mut last=0;
    let mut count=0;
    for ch in text.chars().take(128) {
        if " !?。？！.,".contains(ch){continue;}
        let code=ch.to_ascii_lowercase() as usize;
        add(&mut sum,code%128);
        add(&mut sum,128+(last*31+code)%256);
        last=code;
        count+=2;
    }
    for v in &mut sum{*v=*v*4*256/count.max(1);}
    sum
}
#[cfg(not(guest_qwen))]
fn predict(context:&[i32;D],prev:usize,step:usize)->(usize,i32){
    let mut z=[0;D];
    add(&mut z,N+prev);
    add(&mut z,N+V+step);
    for (x,c) in z.iter_mut().zip(context){*x=(*x*256+c).clamp(-16384,16384);}
    let mut best=(0,i32::MIN);
    let mut second=i32::MIN;
    for (id,row) in WEIGHTS[(N+V+P)*D..].chunks_exact(D).enumerate(){
        let score=z.iter().zip(row).map(|(a,b)|*a*(*b as i8 as i32)).sum::<i32>();
        if score>best.1{second=best.1;best=(id,score);}else{second=second.max(score);}
    }
    (best.0,best.1-second)
}
#[derive(Clone,Copy)]
struct Turn{prompt:[u8;128],len:usize,output:[u8;2048],written:usize}
impl Turn{const EMPTY:Self=Self{prompt:[0;128],len:0,output:[0;2048],written:0};}
/// Session-only, latest first. A new chat clears all six turns.
pub struct Dialog{
    turns:[Turn;6],cursor:usize,
    #[cfg(not(guest_qwen))]
    previous:[i32;D],
}
impl Dialog{
    pub const fn new()->Self{
        Self{
            turns:[Turn::EMPTY;6],cursor:0,
            #[cfg(not(guest_qwen))]
            previous:[0;D],
        }
    }
    pub fn browse(&mut self,older:bool){
        if older{
            if self.cursor+1<self.turns.len() && self.turns[self.cursor+1].len!=0 {self.cursor+=1;}
        }else{self.cursor=self.cursor.saturating_sub(1);}
    }
    pub fn question(&self)->&str{
        let t=&self.turns[self.cursor];
        core::str::from_utf8(&t.prompt[..t.len]).unwrap_or("")
    }
    pub fn reply(&self)->&str{
        let t=&self.turns[self.cursor];
        core::str::from_utf8(&t.output[..t.written]).unwrap_or("")
    }
    pub fn begin(&mut self,text:&str){
        if text.is_empty(){return;}
        self.turns.rotate_right(1);
        self.cursor=0;
        let turn=&mut self.turns[0];
        *turn=Turn::EMPTY;
        let mut n=text.len().min(turn.prompt.len());
        while !text.is_char_boundary(n){n-=1;}
        turn.len=n;
        turn.prompt[..n].copy_from_slice(&text.as_bytes()[..n]);
    }
    pub fn answer(&mut self,text:&str){
        let turn=&mut self.turns[0];
        if text.len()<=turn.output.len(){
            turn.written=text.len();
            turn.output[..text.len()].copy_from_slice(text.as_bytes());
        }
    }
    #[cfg(guest_qwen)]
    pub fn generate(&mut self,text:&str){
        self.begin(text);
    }
    #[cfg(not(guest_qwen))]
    pub fn generate(&mut self,text:&str){
        if text.is_empty(){return;}
        self.begin(text);
        let turn=&mut self.turns[0];
        let mut context=encode(&text[..turn.len]);
        let current=context;
        if text.eq_ignore_ascii_case("how") || text=="怎么做"{
            for (v,old) in context.iter_mut().zip(self.previous){*v+=old/2;}
        }
        self.previous=current;
        turn.written=0;
        let mut prev=0;
        for step in 0..P {
            let (token,margin)=predict(&context,prev,step);
            if step==0 && margin<500_000 {break;}
            if token==0 {if step!=0{return;}break;}
            let ch=ALPHABET.chars().nth(token).unwrap();
            turn.written+=ch.encode_utf8(&mut turn.output[turn.written..]).len();
            prev=token;
        }
        turn.written=0;
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn bounded_history(){
        let mut d=Dialog::new();
        for x in ["hi","hello","你好","terminal","how","pinyin","how"]{d.generate(x);}
        for _ in 0..9{d.browse(true);}
        assert_eq!(d.question(),"hello");
        d.browse(false);assert_eq!(d.question(),"你好");
        d.generate("hello");assert_eq!(d.question(),"hello");
    }
    #[test]fn inference(){
        let mut d=Dialog::new();
        for message in ["hello","你好","who are you","你是谁","help","how to open terminal","open the terminal","怎么打开终端","谢谢","what is the weather","terminal","how","pinyin","how","怎么输入中文","审批","任务","hello there","how do i open the terminal","abc xyz 123"]{
            d.generate(message);
            println!("{} -> {}",message,d.reply());
        }
        d.generate("hello");assert_eq!(d.reply(),"Hello! How can I help?");
        d.generate("你好");assert_eq!(d.reply(),"你好！需要什么帮助？");
        d.generate("terminal");d.generate("how");assert!(d.reply().contains("Ctrl+T"));
        d.generate("pinyin");d.generate("how");assert!(d.reply().contains("Ctrl+Space"));
    }
}
