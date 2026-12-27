// Included inside Stream. No host decision lies between selected experts and
// their consumers. The optional readback below is for verification only.
bool resident=false;
unsigned depth=0, coldSize=0;
bool inspectGraph=false;
Buf inputGraph[40][16];
uint64_t minFree=~0ull,routeDigest=0;
uint64_t graphSteps=0,graphBatches=0,graphLists=0;
double preloadMs=0;
void reservePhysical(uint64_t need=0){
    MEMORYSTATUSEX m={sizeof(m)};
    require(GlobalMemoryStatusEx(&m)&&m.ullAvailPhys>need+(3ull<<30),"physical reserve");
    minFree=std::min<uint64_t>(minFree,m.ullAvailPhys);
}
void loadMappedExperts(IDXGIAdapter3* adapter,unsigned width){
    require(resident&&expanded==pinCount&&expanded<256,"direct expert range");
    finish();
    auto started=Clock::now();
    const unsigned lanes=std::min(width,16u);
    coldSize=256-expanded;
    const uint64_t gateSpan=uint64_t(coldSize)*gateBytes;
    const uint64_t layerBytes=gateSpan+uint64_t(coldSize)*downBytes;
    const uint64_t inputBytes=compactMode?dynamicBytes:staticBytes;
    const uint64_t total=40*(layerBytes+lanes*((inputBytes+65535)&~65535ull));
    auto budget=[&](uint64_t need){
        DXGI_QUERY_VIDEO_MEMORY_INFO m{};
        check(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,&m));
        require(m.CurrentUsage+need+(512ull<<20)<=m.Budget,"mapped residency margin");
        reservePhysical(need);
    };
    budget(total+(compactMode?40ull*((staticBytes+65535)&~65535ull):0));
    for(unsigned i=0;i<40;i++){
        auto& l=layers[i];
        if(deviceCache)l.pageStore=buffer(4096ull+pages*(gateBytes+downBytes),D3D12_HEAP_TYPE_DEFAULT,uav);
        require(l.index==i&&l.map[256]==expanded,"layer table");
        D3D12_HEAP_PROPERTIES hp={D3D12_HEAP_TYPE_CUSTOM,D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,D3D12_MEMORY_POOL_L0,1,1};
        D3D12_RESOURCE_DESC d={};
        d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;d.Width=layerBytes;d.Height=1;d.DepthOrArraySize=1;
        d.MipLevels=1;d.SampleDesc.Count=1;d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        check(dev->CreateCommittedResource(&hp,D3D12_HEAP_FLAG_NONE,&d,D3D12_RESOURCE_STATE_GENERIC_READ,nullptr,IID_PPV_ARGS(&l.uploadSlots)));
        auto* data=(unsigned char*)mapped(l.uploadSlots);
        require(data&&!(uintptr_t(data)&4095)&&!(gateSpan&65535),"aligned DX12 pages");
        coldBatch(l,data,gateSpan,layerBytes);
        l.uploadSlots->Unmap(0,nullptr);
        if(compactMode)createConstants(l);
        for(unsigned a=0;a<lanes;a++)inputGraph[i][a]=buffer(inputBytes,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
        budget(0);
    }
    preloadMs=elapsed(started);
    printf("cold_per_layer=%u direct_bytes=%llu direct_ms=%.3f\n",coldSize,40*layerBytes,preloadMs);fflush(stdout);
}
#include "reuse.hpp"
void residentAdvance(std::vector<Lane*>& lanes){
    require(!lanes.empty()&&lanes.size()<=16&&depth&&(40%depth)==0,"graph dimensions");
    reservePhysical();
    graphSteps+=lanes.size();
    for(unsigned first=0;first<lanes.size();first+=groupLimit){
        const unsigned n=std::min(groupLimit,unsigned(lanes.size())-first);
        wideGroups+=unsigned(n>8);
        ++graphBatches;
        for(unsigned j=0;j<n;j++)active[j]=lanes[first+j];
        auto& record=memo[first/8];
        const bool again=reuseLists&&record.match(active,n);
        if(!again){++recordings;if(reuseLists)openSaved(record,n);}
        for(unsigned i=0;i<40;i++){
            auto& l=layers[i];
            if(!again&&i%depth==0)begin();
            for(unsigned j=0;j<n;j++){
                auto& lane=*active[j];
                lane.x.Swap(inputGraph[i][j]);
                swapLane(lane);
                auto* x=(char*)mapped(in);
                updateInput(l,j,x,n);
                if(deviceCache){
                    auto* u=(unsigned*)x;u[12016]=n;u[12017]=pages;
                    u[12018]=unsigned(history.size()==1&&first==0);u[12019]=coldSize;u[12020]=split(n)?3u:0u;u[12021]=3u;
                }
                in->Unmap(0,nullptr);
                swapLane(lane);
            }
            if(again){
                for(unsigned j=0;j<n;j++)active[j]->x.Swap(inputGraph[i][j]);
                continue;
            }
            phaseWidth=n;
            swapLane(*active[0]);graph(l,1,true,false,true);swapLane(*active[0]);
            phaseWidth=0;
            for(routeLane=inspectGraph?0:1;routeLane<n;routeLane++){
                swapLane(*active[routeLane]);
                transition(work,uav,srcState);
                if(inspectGraph)list->CopyBufferRegion(result.Get(),sizeof(unsigned)*(i*routeWordsPerLayer+routeLane*8),work.Get(),4*1360,8*sizeof(unsigned));
                gather();
                transition(work,srcState,uav);
                swapLane(*active[routeLane]);
            }
            swapLane(*active[0]);stamp(40);if(deviceCache)cacheDispatch(l,n);stamp(41);graph(l,n,false,false,true);swapLane(*active[0]);
            for(unsigned j=0;j<n;j++)active[j]->x.Swap(inputGraph[i][j]);
            if((i+1)%depth==0){closeTimed();runParts(list.Get(),n);++graphLists;}
        }
        if(again)replaySaved(record,n);else if(reuseLists)finishSaved(record);
        if(inspectGraph){
            require(result->GetDesc().Width>=auditBytes,"audit buffer too small");
            auto* ids=(const unsigned*)mapped(result,auditBytes);
            if(deviceCache)checkDeviceCache(ids,n);
            for(unsigned i=0;i<40;i++)for(unsigned j=0;j<n;j++)for(unsigned k=0;k<8;k++){
                const unsigned id=ids[(i*16+j)*8+k];
                require(id<256,"GPU selected invalid expert");
                routeDigest=(routeDigest^id)*1099511628211ull;
                active[j]->route=(active[j]->route^(i*256u+id))*1099511628211ull;
                ++active[j]->visits;
                if(layers[i].map[id]>=65536)++coldRequests;
            }
            D3D12_RANGE none={};result->Unmap(0,&none);
        }
    }
}
