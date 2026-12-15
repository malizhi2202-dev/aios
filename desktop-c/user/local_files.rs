//! User-authored file plans. Model replies never enter this module.
use super::*;
use shell::workspace_path::Path;

pub(super) struct Review {
    pub path: TextBuffer,
    pub content: TextBuffer,
    pub directory: bool,
}
fn task_file(op:u64,path:&str,data:&mut [u8])->i64 {
    syscall(42,op,path.as_ptr() as u64,path.len() as u64,data.as_mut_ptr() as u64,data.len() as u64)
}
fn stored(data:&mut [u8])->i64 { task_file(20,"/",data) }

fn paths(bytes: &[u8], count: usize) -> impl Iterator<Item=&str> {
    bytes.chunks_exact(33).take(count).filter_map(|row|
        core::str::from_utf8(&row[1..][..usize::from(row[0]).min(32)]).ok())
}

fn directory_exists(dir: Path) -> Result<bool,()> {
    if dir == Path::ROOT { return Ok(true); }
    let mut bytes=[0u8;264];
    let n=stored(&mut bytes);
    if n<0 { return Err(()); }
    let found = paths(&bytes,n as usize).any(|p| p.strip_prefix(dir.text()).is_some_and(|s|s.starts_with('/')));
    Ok(found)
}

// The GUI and terminal share one working directory and one filtered listing.
pub(super) fn list(cwd:Path,data:&mut [u8])->i64 {
    let mut bytes=[0u8;264];
    let n=stored(&mut bytes);
    if n<0 { return n; }
    let mut count=0;
    for p in paths(&bytes,n as usize) {
        let Some(child)=cwd.visible(p) else {continue};
        if paths(data,count).any(|x|x.trim_start_matches('/')==child) {continue;}
        let row=&mut data[count*33..][..33];
        row[0]=child.len() as u8+1;
        row[1]=b'/';
        row[2..2+child.len()].copy_from_slice(child.as_bytes());
        count+=1;
    }
    count as i64
}

pub(super) fn pwd() {
    let dir=client().cwd;
    client().set_status(dir.text());
}

pub(super) fn cd(name:&str) {
    let Some(dir)=client().cwd.resolve(name) else {return client().set_status("目录路径无效或过长");};
    match directory_exists(dir) {
        Ok(true)=>{client().cwd=dir;pwd();}
        Ok(false)=>client().set_status("没有这个目录，输入 ls 查看"),
        Err(())=>client().set_status("无法读取目录"),
    }
}

pub(super) fn review(name:&str,content:&str,directory:bool) {
    let Some(path)=client().cwd.child(name) else {return client().set_status("完整路径不能超过 32 字节");};
    if directory && path.child("@").is_none() {return client().set_status("目录路径不能超过 30 字节");}
    let mut file=Review{path:TextBuffer::new(),content:TextBuffer::new(),directory};
    let _=file.path.write_str(path.text());
    let _=file.content.write_str(content);
    client().set_status(if directory {"请确认创建文件夹"} else {"请确认创建文件"});
    client().review=Some(file);
}
pub(super) fn decide(approve:bool) {
    let Some(mut file)=client().review.take() else{return};
    if !approve {return client().set_status("已取消，未写入文件");}
    let path=file.path.as_str();
    let Some(leaf)=Path::ROOT.resolve(path) else {return client().set_status("路径无效");};
    match directory_exists(leaf) {
        Ok(true)=>return client().set_status("目录已存在，未覆盖"),
        Err(())=>return client().set_status("无法核对目录，未写入"),
        _=>{}
    }
    let mut existing=[0u8;512];
    match task_file(19,path,&mut existing){
        -2=>{},
        0.. =>return client().set_status("文件已存在，保留原内容。请换一个文件名"),
        _=>return client().set_status("无法检查文件，未写入"),
    }
    let target=if file.directory {leaf.child("@").unwrap()}else{leaf};
    let n=file.content.len;
    let result=task_file(18,target.text(),&mut file.content.bytes[..n]);
    let mut message=TextBuffer::new();
    if result>=0 {
        let k=task_file(19,target.text(),&mut existing);
        if k!=n as i64 || existing[..n]!=file.content.bytes[..n]{
            return client().set_status("写入后未能核实内容，请先检查文件");
        }
        if file.directory {
            let _=write!(message,"已创建文件夹 {path}    ·    cd {path} 进入");
        } else {let _=write!(message,"已创建 {path}    ·    ls 查看文件");}
        if client().mode==Mode::Graphic {
            client().sessions.home();
            if client().panel==Panel::Files {client().open_panel(Panel::Files);}
            client().result_len=0;
            client().dialog=dialog::Dialog::new();
            let _=message.write_str("    Ctrl + F 打开文件");
        }
    }else{
        let _=message.write_str(match result{
            -11=>"文件已存在，保留原内容",
            -28=>"工作区已满，最多 8 个文件或目录",
            -1001=>"写入状态未确认，请先检查文件",
            _=>"无法创建文件，请检查工作区",
        });
    }
    client().set_status(message.as_str());
}
pub(super) fn show(name:&str) {
    let Some(path)=client().cwd.child(name) else {return client().set_status("路径过长");};
    let mut bytes=[0u8;512];
    let n=task_file(19,path.text(),&mut bytes);
    client().set_status(match n{
        -2=>"没有这个文件，输入 ls 查看文件名",
        0=>"空文件",
        1..=512=>core::str::from_utf8(&bytes[..n as usize]).unwrap_or("无法显示二进制文件"),
        _=>"读取文件失败",
    });
}
pub(super) fn names(){
    let mut bytes=[0u8;264];
    let n=list(client().cwd,&mut bytes);
    if n<=0 {return client().set_status(if n==0{"还没有文件，试试 create hello.txt Hello"}else{"文件列表不可用"});}
    let mut text=[0u8;264];
    let mut used=0;
    for row in bytes.chunks_exact(33).take(n as usize){
        if let Ok(name)=core::str::from_utf8(&row[1..][..usize::from(row[0]).min(32)]) {
            let leaf=name.trim_start_matches('/').as_bytes();
            if used>0 { text[used]=b' ';used+=1; }
            text[used..used+leaf.len()].copy_from_slice(leaf);
            used+=leaf.len();
        }
    }
    client().set_status(core::str::from_utf8(&text[..used]).unwrap_or("文件名无效"));
}
