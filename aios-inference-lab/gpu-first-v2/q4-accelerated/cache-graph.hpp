// A single dispatch updates one layer's cache. Fill is driven by the GPU's
// own compact miss list. No CPU route readback is required to run this path.
static constexpr unsigned routeWordsPerLayer=16*8;
static constexpr unsigned routeWords=40*routeWordsPerLayer;
static constexpr unsigned counterWordsPerLayer=4;
static constexpr unsigned auditBytes=(routeWords+40*counterWordsPerLayer)*sizeof(unsigned);
static_assert(auditBytes==21120 && sizeof(unsigned)==4,"route audit layout");
static constexpr unsigned counterOffset(unsigned layer){return routeWords+counterWordsPerLayer*layer;}
unsigned pipeMode=0;
uint64_t earlyCalls=0,lateCalls=0;
bool deviceCache=false;
unsigned pages=0;bool deferDown=false;uint64_t downFills=0;
uint64_t fills=0,served=0,bypassed=0,planCalls=0;
void cacheDispatch(Layer& l,unsigned n){
    auto sync=[&](){
        D3D12_RESOURCE_BARRIER b={};b.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
        list->ResourceBarrier(1,&b);
    };
    bindConstants(l);list->SetComputeRootShaderResourceView(1,in->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(2,work->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(3,l.uploadSlots->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(5,l.pageStore->GetGPUVirtualAddress());
    list->SetPipelineState(stages[split(n)?103:trackRank?54:38].Get());list->Dispatch(1,1,1);sync();stamp(38);
    beforeExperts(l,n);
    const unsigned fills=std::min(8*n,pages);
    if(!pipeMode){
        list->SetPipelineState(stages[52].Get());list->Dispatch(24,fills,1);
    }else{
        ++earlyCalls;
        require(trackRank&&deferDown&&n<=16,"invalid warm expert plan");
        list->SetComputeRootShaderResourceView(0,l.up->GetGPUVirtualAddress());
        if(pipeMode==1){
            list->SetPipelineState(stages[52].Get());list->Dispatch(24,fills,1);
            // No producer-consumer dependency between these two jobs.
            list->SetPipelineState(stages[expertSwitch?96:65].Get());list->Dispatch(64,n,9);
        }else{
            const unsigned span=pipeMode==2?24:8;
            list->SetPipelineState(stages[expertSwitch?98:pipeMode==2?67:68].Get());
            list->Dispatch(144*n+span*fills,1,1);
        }
    }
    sync();stamp(39);
    ++planCalls;
    if(inspectGraph){
        transition(work,uav,srcState);
        list->CopyBufferRegion(result.Get(),sizeof(unsigned)*counterOffset(l.index),work.Get(),sizeof(unsigned)*(31552+16),sizeof(unsigned)*counterWordsPerLayer);
        transition(work,srcState,uav);
    }
}
void checkDeviceCache(const unsigned* data,unsigned n){
    for(unsigned i=0;i<40;i++){
        const unsigned* ids=data+i*routeWordsPerLayer;
        const unsigned* counters=data+counterOffset(i);
        unsigned cold=0;bool seen[256]={};
        for(unsigned j=0;j<n*8;j++){
            const unsigned id=ids[j];require(id<256,"invalid route");
            if(!seen[id]&&layers[i].map[id]>=65536)++cold;
            seen[id]=true;
        }
        if(!(counters[0]<=counters[3]&&counters[3]<=pages&&cold==counters[0]+counters[1]+counters[2]&&counters[1]+counters[3]==pages)){
            fprintf(stderr,"audit layer=%u n=%u pages=%u unique=%u fills=%u hits=%u bypass=%u available=%u\n",
                i,n,pages,cold,counters[0],counters[1],counters[2],counters[3]);
        }
        require(counters[0]<=counters[3]&&counters[3]<=pages,"invalid eviction count");
        require(cold==counters[0]+counters[1]+counters[2],"device residency accounting");
        require(counters[1]+counters[3]==pages,"pinning mismatch");
        fills+=counters[0];served+=counters[1];bypassed+=counters[2];
    }
}
