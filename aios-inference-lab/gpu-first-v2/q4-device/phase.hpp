// Replay one stage across independent lanes, then synchronize its consumers.
// Called with lane 0 swapped into work/in. No per-lane scratch is shared.
unsigned phaseWidth=0;
bool phases=std::getenv("AIOS_PHASES")!=nullptr;
void dispatchPhase(unsigned groups){
    if(predicting)list->Dispatch(phaseWidth,groups,1);
    else for(unsigned j=0;j<phaseWidth;j++){
        auto& input=j?active[j]->x:in;
        auto& scratch=j?active[j]->w:work;
        list->SetComputeRootShaderResourceView(1,input->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(2,scratch->GetGPUVirtualAddress());
        list->Dispatch(groups,1,1);
    }
    D3D12_RESOURCE_BARRIER sync={};
    sync.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
    list->ResourceBarrier(1,&sync);
}
