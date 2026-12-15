//! User-authored file plans. Model replies never enter this module.
use super::*;

pub(super) struct Review {
    pub path: TextBuffer,
    pub content: TextBuffer,
}
fn task_file(op:u64,path:&str,data:&mut [u8])->i64 {
    syscall(42,op,path.as_ptr() as u64,path.len() as u64,data.as_mut_ptr() as u64,data.len() as u64)
}
pub(super) fn list(data:&mut [u8])->i64{task_file(20,"/",data)}
pub(super) fn review(name:&str,content:&str) {
    let mut file=Review{path:TextBuffer::new(),content:TextBuffer::new()};
    let _=write!(file.path,"/{name}");
    let _=file.content.write_str(content);
    client().review=Some(file);
}
pub(super) fn decide(approve:bool) {
    let Some(mut file)=client().review.take() else{return};
    if !approve {return client().set_status("已取消，未写入文件");}
    let path=file.path.as_str();
    let mut existing=[0u8;512];
    match task_file(19,path,&mut existing){
        -2=>{},
        0.. =>return client().set_status("文件已存在，保留原内容。请换一个文件名"),
        _=>return client().set_status("无法检查文件，未写入"),
    }
    let n=file.content.len;
    let result=task_file(18,path,&mut file.content.bytes[..n]);
    let mut message=TextBuffer::new();
    if result>=0 {
        let k=task_file(19,path,&mut existing);
        if k!=n as i64 || existing[..n]!=file.content.bytes[..n]{
            return client().set_status("写入后未能核实内容，请先检查文件");
        }
        let _=write!(message,"已创建 {path}    ·    ls 查看文件");
        if client().mode==Mode::Graphic {
            client().sessions.home();
            client().result_len=0;
            client().dialog=dialog::Dialog::new();
            let _=message.write_str("    Ctrl + F 打开文件");
        }
    }else{
        let _=message.write_str(match result{
            -11=>"文件已存在，保留原内容",
            -28=>"工作区已满，最多 8 个文件",
            -1001=>"写入状态未确认，请先检查文件",
            _=>"无法创建文件，请检查工作区",
        });
    }
    client().set_status(message.as_str());
}
pub(super) fn show(name:&str) {
    let mut path=TextBuffer::new();
    let _=write!(path,"/{name}");
    let mut bytes=[0u8;512];
    let n=task_file(19,path.as_str(),&mut bytes);
    client().set_status(match n{
        -2=>"没有这个文件，输入 ls 查看文件名",
        0=>"空文件",
        1..=512=>core::str::from_utf8(&bytes[..n as usize]).unwrap_or("无法显示二进制文件"),
        _=>"读取文件失败",
    });
}
pub(super) fn names(){
    let mut bytes=[0u8;264];
    let n=list(&mut bytes);
    if n<=0 {return client().set_status(if n==0{"还没有文件，试试 create hello.txt Hello"}else{"文件列表不可用"});}
    let mut text=TextBuffer::new();
    for row in bytes.chunks_exact(33).take(n as usize){
        if let Ok(name)=core::str::from_utf8(&row[1..][..usize::from(row[0]).min(32)]) {
            let _=write!(text,"{}  ",name.trim_start_matches('/'));
        }
    }
    client().set_status(text.as_str());
}
