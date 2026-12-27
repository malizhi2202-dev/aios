#pragma once
struct File {
    HANDLE h=INVALID_HANDLE_VALUE;
    File()=default;
    File(const File&)=delete;
    ~File(){if(h!=INVALID_HANDLE_VALUE)CloseHandle(h);}
    void open(const std::string& name){
        h=CreateFileA(name.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                      FILE_FLAG_OVERLAPPED|FILE_FLAG_NO_BUFFERING,nullptr);
        require(h!=INVALID_HANDLE_VALUE,"direct file open");
    }
};
struct Read {
    static inline uint64_t issued=0;
    OVERLAPPED op{};
    HANDLE file=nullptr;
    DWORD size=0;
    Read()=default;
    Read(const Read&)=delete;
    bool finish(){
        if(!file)return true;
        DWORD got=0;
        BOOL ok=GetOverlappedResult(file,&op,&got,TRUE);
        file=nullptr;
        return ok && got==size;
    }
    ~Read(){finish();if(op.hEvent)CloseHandle(op.hEvent);}
    void issue(File& f,unsigned id,unsigned bytes,void* dst){
        require(!file,"outstanding read");
        HANDLE e=op.hEvent;
        if(!e)e=CreateEventW(nullptr,TRUE,FALSE,nullptr);
        op={};op.hEvent=e;
        require(e && ResetEvent(e),"read event");
        op.Offset=id*bytes;
        size=bytes;
        if(!ReadFile(f.h,dst,size,nullptr,&op))
            require(GetLastError()==ERROR_IO_PENDING,"direct read");
        ++issued;file=f.h;
    }
};
static_assert(gateBytes%4096==0 && downBytes%4096==0 && 256ull*gateBytes<=UINT_MAX);
inline unsigned char* alignedSlot(Bytes& b){
    return reinterpret_cast<unsigned char*>((uintptr_t(b.data())+4095)&~uintptr_t(4095));
}
