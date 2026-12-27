// Included inside Stream. Two extra lists per layer only for wide groups.
// List A writes the GPU-selected locations and the INT16 inputs. While B
// runs the GPU experts, the CPU can read A and write its own upload.
// C consumes CPU results, then produces A for the next layer.
static constexpr unsigned inputPitch=4352+32, downPitch=2048*4;
static constexpr unsigned debugWords=13120+9*2048-1408;
unsigned activeFloor=4,assistMode=0;
std::unique_ptr<side::Pool> helpers;
std::vector<unsigned char> lutCopy;
Buf sideInput,sideUpload,sideDebug;
ComPtr<ID3D12GraphicsCommandList> parts[80];
uint64_t sideLists=0,sideJobs=0,sideLayers=0,sideMatches=0,sideReads=0,sideChecks=0,sideBusy=0;
unsigned sideMax=0;
double sideWait=0,sideCompute=0;
const unsigned char* hostViews[40]{};
const unsigned char* sideView=nullptr;
const unsigned char* debugView=nullptr;
float* hostOut=nullptr;
bool split(unsigned n)const{return assistMode&&n>=activeFloor;}
void initHelpers(){
    if(helpers)return;
    require(side::supported(),"missing AVX-512 feature");
    helpers=std::make_unique<side::Pool>();
    require(lutCopy.size()==sizeof(helpers->table.values),"CPU rounding table bounds");
    memcpy(helpers->table.values,lutCopy.data(),lutCopy.size());
    helpers->launch(13);
    sideInput=buffer(16*inputPitch,D3D12_HEAP_TYPE_READBACK,dest);
    sideUpload=buffer(16*8*downPitch,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
    sideDebug=buffer(16*debugWords*4,D3D12_HEAP_TYPE_READBACK,dest);
    sideView=(const unsigned char*)mapped(sideInput,16*inputPitch);
    debugView=(const unsigned char*)mapped(sideDebug,16*debugWords*4);
    hostOut=(float*)mapped(sideUpload);
    memset(hostOut,0,16*8*downPitch);
    for(auto& l:layers){
        auto bytes=uint64_t(coldSize)*(gateBytes+downBytes);
        require(l.uploadSlots->GetDesc().Width==bytes,"expert view bounds");
        hostViews[l.index]=(const unsigned char*)mapped(l.uploadSlots,bytes);
    }
}
void divide(Layer& l,unsigned k){
    check(list->Close());
    list.Swap(parts[2*l.index+k]);
    if(list)check(list->Reset(alloc.Get(),nullptr));
    else check(dev->CreateCommandList(0,q->GetDesc().Type,alloc.Get(),nullptr,IID_PPV_ARGS(&list)));
    list->SetComputeRootSignature(root.Get());bindConstants(l);
    list->SetComputeRootShaderResourceView(4,rounding->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(1,in->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(2,work->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(3,l.uploadSlots->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(5,l.pageStore->GetGPUVirtualAddress());
}
void beforeExperts(Layer& l,unsigned n){
    if(!split(n))return;
    transition(work,uav,srcState);
    for(unsigned j=0;j<n;j++){
        const auto base=4ull*laneAt(j,0,stride);
        list->CopyBufferRegion(sideInput.Get(),j*inputPitch,work.Get(),base,4352);
        list->CopyBufferRegion(sideInput.Get(),j*inputPitch+4352,work.Get(),base+4*31552,32);
    }
    transition(work,srcState,uav);
    divide(l,0);
}
void beforeMerge(Layer& l,unsigned n){
    if(!split(n))return;
    if(assistMode==1){
        transition(work,uav,srcState);
        for(unsigned j=0;j<n;j++){
            const auto base=4ull*laneAt(j,0,stride);
            list->CopyBufferRegion(sideDebug.Get(),4*j*debugWords,work.Get(),base+4*1408,4*debugWords);
        }
        transition(work,srcState,uav);
    }
    divide(l,1);
}
void compareExpert(const side::Work& w){
    const auto& t=helpers->table;
    alignas(64) float up[1024];side::Input<16> mid;
    side::project<64,1024>(w.gate,*w.x,up);
    side::middle(t,up,mid);
    const auto start=debugView+4*w.lane*debugWords;
    auto match=[&](const char* stage,const void* cpu,unsigned gpu,unsigned words){
        auto* dst=start+4*(gpu-1408);
        if(!memcmp(cpu,dst,4*words)){sideChecks+=words;return;}
        unsigned bad=0;
        for(unsigned k=0;k<words;k++){
            unsigned a,b;memcpy(&a,(const char*)cpu+4*k,4);memcpy(&b,dst+4*k,4);
            if(a!=b){
                if(bad<4)fprintf(stderr,"lane=%u job=%u stage=%s k=%u CPU=%08x GPU=%08x\n",w.lane,w.expert,stage,k,a,b);
                ++bad;
            }
        }
        fprintf(stderr,"mismatch %s %u/%u\n",stage,bad,words);
        require(false,"inexact assisted result");
    };
    match("up",up,1408+w.expert*1024,1024);
    match("mid",&mid,10624+w.expert*272,272);
    match("down",w.y,13120+w.expert*2048,2048);
    ++sideMatches;
}
void runParts(ID3D12CommandList* last,unsigned n){
    if(!split(n)){execute(last);return;}
    require(helpers&&n<=16&&depth==40&&reuseLists,"assist plan");
    side::Input<64> inputs[16];
    for(unsigned i=0;i<40;i++){
        const auto started=Clock::now();
        submit(parts[2*i].Get());
        const auto readySeq=seq;
        submit(parts[2*i+1].Get());sideLists+=2;++sideLayers;
        if(fence->GetCompletedValue()<readySeq){
            check(fence->SetEventOnCompletion(readySeq,event));
            require(WaitForSingleObject(event,30000)==WAIT_OBJECT_0,"helper input timeout");
        }
        auto completed=fence->GetCompletedValue();
        require(completed>=readySeq&&completed<=seq,"device failure on helper read");
        sideWait+=elapsed(started);
        const auto startedCPU=Clock::now();
        unsigned total=0;
        for(unsigned j=0;j<n;j++){
            const auto* row=sideView+j*inputPitch;
            memcpy(inputs+j,row,4352);
            for(unsigned k=0;k<8;k++){
                unsigned loc;memcpy(&loc,row+4352+4*k,4);
                if(loc<65536)continue;
                const auto slot=loc-65536;
                if(slot>=coldSize){finish();require(false,"invalid bypass slot");}
                ++sideReads;
                if(assistMode==2&&(slot&1))continue;
                const auto* region=hostViews[i];
                helpers->jobs[total++]={region+slot*gateBytes,region+coldSize*gateBytes+slot*downBytes,
                    inputs+j,hostOut+(j*8+k)*2048,j,k};
            }
        }
        helpers->run(total);
        sideJobs+=total;
        sideMax=std::max(sideMax,total);
        sideCompute+=elapsed(startedCPU);
        sideBusy+=unsigned(fence->GetCompletedValue()>=seq&&total>0);
        if(assistMode==1){
            finish();
            for(unsigned t=0;t<total;t++)compareExpert(helpers->jobs[t]);
        }
        // The upload is complete before the next call to submit(). Its
        // consumer precedes the next readback signal in this same queue.
    }
    execute(last);
}
