// Synchronous interface over bounded concurrent unbuffered Windows reads.
// A reader owns its events. No buffers or completions outlive read().
use std::{fs::File, os::windows::io::{AsRawHandle,FromRawHandle,OwnedHandle,RawHandle}, ptr, sync::Arc};

#[repr(C)]
struct Request {
    internal: usize, high: usize, offset: u64, event: RawHandle,
}
const _: () = assert!(size_of::<Request>()==32);
#[link(name="kernel32")]
unsafe extern "system" {
    fn CreateEventW(attrs: RawHandle, manual:i32, initial:i32, name:*const u16)->RawHandle;
    fn ReOpenFile(file:RawHandle,access:u32,share:u32,flags:u32)->RawHandle;
    fn ReadFile(file:RawHandle,buf:*mut u8,bytes:u32,count:*mut u32,request:*mut Request)->i32;
    fn GetOverlappedResult(file:RawHandle,request:*mut Request,count:*mut u32,wait:i32)->i32;
    fn GetLastError()->u32;
}

const MAX:usize=16;
#[derive(Default)]
pub struct Reader {
    events:Vec<OwnedHandle>,
    files:Vec<(Arc<File>,OwnedHandle)>,
}

impl Reader {
    // Returns false only after draining accepted requests. The caller can retry
    // synchronously on the original handle, replacing the whole output.
    pub fn read(&mut self, src:&Arc<File>, offset:u64, dst:&mut [u8], pieces:usize)->bool {
        if !(2..=MAX).contains(&pieces) || dst.is_empty() || dst.len()>u32::MAX as usize
            || !dst.len().is_multiple_of(pieces*4096) || !offset.is_multiple_of(4096)
            || offset.checked_add(dst.len() as u64).is_none()
            || dst.as_ptr().align_offset(4096)!=0 {return false;}
        while self.events.len()<pieces {
            let ev=unsafe {CreateEventW(ptr::null_mut(),1,0,ptr::null())};
            if ev.is_null(){return false;}
            self.events.push(unsafe {OwnedHandle::from_raw_handle(ev)});
        }
        let file=if let Some((_,fd))=self.files.iter().find(|(s,_)|Arc::ptr_eq(src,s)){
            fd.as_raw_handle()
        }else{
            // Only reopen private, read-only model handles. Keep the original synchronous.
            let fd=unsafe {ReOpenFile(src.as_raw_handle(),0x80000000,7,0x60000000)};
            if fd as isize == -1 || fd.is_null(){return false;}
            if self.files.len()>=48 {self.files.remove(0);}
            self.files.push((src.clone(),unsafe {OwnedHandle::from_raw_handle(fd)}));
            fd
        };
        let mut requests=[const {std::mem::MaybeUninit::<Request>::uninit()};MAX];
        let req=requests.as_mut_ptr().cast::<Request>();
        let base=dst.as_mut_ptr();
        let n=dst.len()/pieces;
        let mut count=0;
        let mut ok=true;
        // All validation and resource allocation precede submission. No early
        // return, allocation or unwind between submission and last completion.
        unsafe {
            for i in 0..pieces {
                let r=req.add(i);
                r.write(Request{internal:0,high:0,offset:offset+(i*n) as u64,
                                event:self.events.get_unchecked(i).as_raw_handle()});
                if ReadFile(file,base.add(i*n),n as u32,ptr::null_mut(),r)==0 && GetLastError()!=997 {
                    ok=false; break;
                }
                count+=1;
            }
            for i in 0..count {
                let mut got=0;
                if GetOverlappedResult(file,req.add(i),&mut got,1)==0 || got!=n as u32 {ok=false;}
            }
        }
        ok
    }
}
