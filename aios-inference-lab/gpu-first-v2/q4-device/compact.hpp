// X is immutable t4, Z is the dynamic SRV at t1. In the control both
// views point at the original (layer, lane) allocation. Compact mode has
// one X per layer and one small independent Z per (layer, lane).
unsigned compactMode=0;
uint64_t constantBytes=0;
static constexpr uint64_t dynamicBytes=65536;
static constexpr uint64_t staticBytes=8*8192+(257ull+extraInput)*4;
static_assert(12032*4<=dynamicBytes&&4000+64<=12000);
static_assert((150000+57344)*4<=staticBytes&&normal+8192==coreInput);
void createConstants(Layer& l){
    require(compactMode>0&&compactMode<=3&&!l.constants,"constant layout");
    require(l.params.size()>=16384*4ull&&coreInput*4ull+l.params.size()-16384*4ull<=140000*4ull,"parameter bounds");
    auto src=buffer(staticBytes,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
    auto* ptr=(char*)mapped(src);
    memcpy(ptr+4*header,&l.index,4);
    memcpy(ptr+8*8192,l.map.data(),257*4);
    memcpy(ptr+4*normal,l.params.data(),8192*4);
    memcpy(ptr+4*140000,l.params.data()+8192*4,8192*4);
    memcpy(ptr+4*coreInput,l.params.data()+16384*4,l.params.size()-16384*4);
    if(l.index==1){
        require(pleParams.size()==57344*4ull,"PLE constants");
        memcpy(ptr+4*150000,pleParams.data(),pleParams.size());
    }
    src->Unmap(0,nullptr);
    constantBytes+=4ull+257*4+l.params.size()+(l.index==1?pleParams.size():0);
    if(compactMode==3){
        l.constants=buffer(staticBytes,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COPY_DEST);
        begin();list->CopyResource(l.constants.Get(),src.Get());
        transition(l.constants,D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        check(list->Close());execute();
    }else l.constants=src;
}
void bindConstants(Layer& l){
    auto& c=compactMode?l.constants:in;
    list->SetComputeRootShaderResourceView(6,c->GetGPUVirtualAddress());
}
