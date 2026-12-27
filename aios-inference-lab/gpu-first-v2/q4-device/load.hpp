// Within Stream. Two files per block. Unbuffered reads are page-aligned
// and their completions are checked before each staging region is recycled.
unsigned pinCount=0;bool trackRank=false;

ID3D12Resource* initializedRows[40][16]={};
uint64_t fixedReads=0,coldReads=0,uploaded=0,savedInput=0;
double groupedFixedMs=0;
static constexpr unsigned ioDepth=8;
static_assert(gateBytes%4096==0&&downBytes%4096==0);
void fixedBatch(Layer& l,unsigned hot,const std::array<unsigned,256>& rank,Bytes& g,Bytes& d){
    require(hot==pinCount&&direct&&g.size()==hot*gateBytes&&d.size()==hot*downBytes,"immutable hot layout");
    auto started=Clock::now();
    constexpr size_t stride=gateBytes+downBytes;
    Bytes staging(ioDepth*stride+4095);
    auto* ptr=(unsigned char*)((uintptr_t(staging.data())+4095)&~uintptr_t(4095));
    require(ptr>=staging.data()&&ptr+ioDepth*stride<=staging.data()+staging.size(),"hot alignment");
    Read pending[ioDepth][2];
    for(unsigned start=0;start<hot;start+=ioDepth){
        const unsigned n=std::min(ioDepth,hot-start);
        for(unsigned k=0;k<n;k++){
            auto id=rank[start+k];
            require(id<256&&l.map[id]==UINT_MAX,"bad hot expert ID");
            l.map[id]=start+k;
            pending[k][0].issue(l.gateFile,id,gateBytes,ptr+stride*k);
            pending[k][1].issue(l.downFile,id,downBytes,ptr+stride*k+gateBytes);
        }
        for(unsigned k=0;k<n;k++){
            require(pending[k][0].finish()&&pending[k][1].finish(),"incomplete hot expert");
            memcpy(g.data()+gateBytes*(start+k),ptr+stride*k,gateBytes);
            memcpy(d.data()+downBytes*(start+k),ptr+stride*k+gateBytes,downBytes);
            ++fixedReads;
        }
    }
    groupedFixedMs+=elapsed(started);
}
void coldBatch(Layer& l,unsigned char* data,uint64_t gateSpan,uint64_t width){
    require(coldSize+pinCount==256&&direct&&gateSpan==uint64_t(coldSize)*gateBytes,"immutable cold layout");
    require(width==gateSpan+uint64_t(coldSize)*downBytes&&!(uintptr_t(data)&4095),"cold bounds");
    Read pending[ioDepth][2];
    unsigned next=0;
    for(unsigned start=0;start<256;start+=ioDepth){
        for(unsigned k=0;k<ioDepth;k++){
            const unsigned id=start+k;
            if(l.map[id]!=UINT_MAX){require(l.map[id]<pinCount,"unexpected hot index");continue;}
            require(next<coldSize,"cold expert overflow");
            l.map[id]=65536+next;
            pending[k][0].issue(l.gateFile,id,gateBytes,data+uint64_t(next)*gateBytes);
            pending[k][1].issue(l.downFile,id,downBytes,data+gateSpan+uint64_t(next)*downBytes);
            ++next;
        }
        for(unsigned k=0;k<ioDepth;k++)
            require(pending[k][0].finish()&&pending[k][1].finish(),"incomplete cold expert");
    }
    require(next==coldSize,"cold count");
    coldReads+=next;
}
// Each buffer is owned by a single (layer, lane ordinal) and retains its
// constant data. Only request-specific fields can change across uses.
void updateInput(Layer& l,unsigned j,char* x,unsigned n){
    const unsigned pos=unsigned(history.size()-1);
    const uint64_t repeated=4ull+257*4+l.params.size()+(l.index==1?pleParams.size():0);
    require(l.constants&&in->GetDesc().Width==dynamicBytes,"wrong dynamic input");
    if(!initializedRows[l.index][j])initializedRows[l.index][j]=in.Get();
    require(initializedRows[l.index][j]==in.Get(),"input owner changed");
    memcpy(x,&pos,4);savedInput+=repeated;
    if(l.index==0){
        embedFile.seekg(uint64_t(history.back())*1152);
        require(bool(embedFile.read(x+3000*4,1152)),"embedding read");
    }
    if(l.index==1)lookup(x+4);
    if(l.index%4==3){
        float rot[64];
        for(unsigned i=0;i<32;i++){
            float a=pos*std::pow(1e7f,-float(i)/32);
            rot[2*i]=std::sin(a);rot[2*i+1]=std::cos(a);
        }
        memcpy(x+4*4000,rot,sizeof(rot));
    }
    for(unsigned k=0;k<n;k++)((unsigned*)x)[12000+k]=511;
}
