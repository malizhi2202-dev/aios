// A closed D3D12 command list can be reissued after its fence completes.
// Only the GPU commands are retained. Every active request's inputs are
// replaced and its state is advanced by the device on every application.
struct SavedList {
    ComPtr<ID3D12GraphicsCommandList> commands;
    ComPtr<ID3D12CommandAllocator> storage;
    ID3D12Resource* lanes[16]={};
    unsigned width=0;
    std::array<unsigned,38> stages{};
    bool match(Lane* const* current,unsigned n) const{
        if(!commands||!storage||n!=width)return false;
        for(unsigned j=0;j<n;j++)if(lanes[j]!=current[j]->w.Get())return false;
        return true;
    }
};
SavedList memo[2];
bool reuseLists=false;
unsigned recordings=0,reissues=0;
void changeLists(SavedList& x){
    require(fence->GetCompletedValue()==seq,"command storage still in flight");
    list.Swap(x.commands);alloc.Swap(x.storage);
}
void openSaved(SavedList& x,unsigned n){
    require(depth==40&&deviceCache&&resident&&fusion==7&&selectMode==1&&four&&wide&&!measure,"unsupported list state");
    if(!x.storage){
        auto type=q->GetDesc().Type;
        check(dev->CreateCommandAllocator(type,IID_PPV_ARGS(&x.storage)));
        check(dev->CreateCommandList(0,type,x.storage.Get(),nullptr,IID_PPV_ARGS(&x.commands)));
        check(x.commands->Close());
    }
    for(unsigned k=0;k<38;k++)x.stages[k]=stageCounts[k];
    for(unsigned j=0;j<n;j++)x.lanes[j]=active[j]->w.Get();
    x.width=n;
    changeLists(x);
}
void finishSaved(SavedList& x){
    changeLists(x);
    for(unsigned k=0;k<38;k++)x.stages[k]=stageCounts[k]-x.stages[k];
    require(x.stages[2]==40&&x.stages[36]==40&&x.stages[37]==40&&x.stages[10]==80&&x.stages[34]==80,"recorded graph counters");
}
void replaySaved(SavedList& x,unsigned n){
    require(x.match(active,n)&&depth==40&&!measure&&fence->GetCompletedValue()==seq,"invalid graph replay");
    runParts(x.commands.Get(),n);++reissues;++graphLists;
    // These count the kernels executed by the saved list, not host recording
    // operations. The allocation and stage layout are fixed for the trial.
    for(unsigned k=0;k<38;k++)stageCounts[k]+=x.stages[k];
    selectCount+=x.stages[2];mixLaunch+=x.stages[10];
    gateLaunch+=x.stages[36];downLaunch+=x.stages[37];
    gateRows+=x.stages[36];downRows+=x.stages[37];allExperts+=x.stages[36];
    outputCalls+=n*x.stages[33];routerCalls+=n*x.stages[32];inputRows+=n*x.stages[35];
    wideCalls+=x.stages[34];alternateCalls+=x.stages[34];
    planCalls+=x.stages[2];
    if(tileMode&1){tileDowns+=x.stages[34];tilePacks+=x.stages[34];}
    if(tileMode&2)tileNorms+=x.stages[7]+x.stages[27];
    if(pairMode&1)packedUp+=x.stages[36];
    if(pairMode&2)packedDown+=x.stages[37];
    if(pairedProjections){
        dualIn+=x.stages[12]+x.stages[35];
        dualOut+=x.stages[33];dualRouter+=x.stages[32];
    }
    if(deferDown)downFills+=x.stages[36];
    if(pipeMode){earlyCalls+=x.stages[36];lateCalls+=x.stages[36];}
}
