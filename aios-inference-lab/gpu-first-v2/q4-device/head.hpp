// Output commands are never in the layer replay lists. This table may be
// reused as soon as the preceding prediction has returned its token IDs.
bool pairedProjections=false,groupedOutput=false,predicting=false;
unsigned headGroups=0,headItems=0,dualIn=0,dualOut=0,dualRouter=0;
ComPtr<ID3D12DescriptorHeap> headViews;
ID3D12Resource* outputView[16]={};

void bindOutputs(){
    require(phaseWidth>1&&phaseWidth<=16&&predicting,"head batch range");
    require(fence->GetCompletedValue()==seq,"active descriptor table");
    if(!headViews){
        D3D12_DESCRIPTOR_HEAP_DESC h={D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,16,D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,0};
        check(dev->CreateDescriptorHeap(&h,IID_PPV_ARGS(&headViews)));
    }
    auto base=headViews->GetCPUDescriptorHandleForHeapStart();
    const SIZE_T pitch=dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    for(unsigned j=0;j<16;++j){
        auto* state=(j&&j<phaseWidth)?active[j]->w.Get():work.Get();
        require(state&&state->GetDesc().Width==4ull*(8*stride+extraWork),"state view");
        if(state==outputView[j])continue;
        D3D12_UNORDERED_ACCESS_VIEW_DESC d={};
        d.ViewDimension=D3D12_UAV_DIMENSION_BUFFER;
        d.Buffer.NumElements=8*stride+extraWork;
        d.Buffer.StructureByteStride=4;
        dev->CreateUnorderedAccessView(state,nullptr,&d,{base.ptr+j*pitch});
        outputView[j]=state;
    }
    ID3D12DescriptorHeap* heaps[]={headViews.Get()};
    list->SetDescriptorHeaps(1,heaps);
    list->SetComputeRootDescriptorTable(7,headViews->GetGPUDescriptorHandleForHeapStart());
}
void predictGroup(Lane** lanes,unsigned n,unsigned* tokens){
    require(groupedOutput&&n>1&&n<=16&&!phaseWidth,"batch head width");
    ++headGroups;headItems+=n;
    for(unsigned j=0;j<n;j++)active[j]=lanes[j];
    swapLane(*active[0]);
    // The final normalization tensor is common to every request.
    require(in->GetDesc().Width>=4ull*normal+finalNorm.size(),"norm bounds");
    memcpy((char*)mapped(in)+4*normal,finalNorm.data(),finalNorm.size());
    in->Unmap(0,nullptr);
    phaseWidth=n;predicting=true;
    begin();list->SetComputeRootSignature(root.Get());bindOutputs();
    list->SetComputeRootShaderResourceView(6,in->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(1,in->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(2,work->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(3,missG->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(4,rounding->GetGPUVirtualAddress());
    mixLive(finalDown,finalUp,false);
    dispatchLive(11,16,lm);dispatchLive(28,vocab/128,lm);dispatchLive(29,1,lm);
    for(unsigned j=0;j<n;j++){
        auto& dst=j?active[j]->w:work;
        transition(dst,uav,srcState);
        list->CopyBufferRegion(result.Get(),4*j,dst.Get(),0,4);
        transition(dst,srcState,uav);
    }
    closeTimed();execute();
    const auto* ids=(const unsigned*)mapped(result,4*n);
    for(unsigned j=0;j<n;j++){require(ids[j]<vocab,"invalid output");tokens[j]=ids[j];}
    D3D12_RANGE none={};result->Unmap(0,&none);
    swapLane(*active[0]);
    phaseWidth=0;predicting=false;
}
