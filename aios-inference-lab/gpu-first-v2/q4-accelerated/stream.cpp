// AIOS GPU-First V2. The CPU sets up resources, loads immutable expert
// planes and submits commands. All routing and matrix operations stay on GPU.
#include "device.hpp"
#include <numeric>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <psapi.h>
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point s){return std::chrono::duration<double,std::milli>(Clock::now()-s).count();}
constexpr unsigned gateBytes=1024*1152,downBytes=2048*288,slots=64;
constexpr auto srv=D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto srcState=D3D12_RESOURCE_STATE_COPY_SOURCE;
constexpr auto dest=D3D12_RESOURCE_STATE_COPY_DEST;
constexpr auto uav=D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
#include "direct.hpp"

#include "layout.hpp"
#include "cold.hpp"
#include "worker.hpp"
struct Layer {
    Buf mlpDown,mlpUp;
    Bytes params;
    unsigned index=0;
    Buf mixDown,mixUp;
    Buf inputProj,outputProj;
    unsigned projRows=0;
    File gateFile,downFile;
    Buf uploadSlots,pageStore,constants;
    Buf gate,up,down;
    std::array<unsigned,257> map;
};

void* mapped(Buf& b,size_t bytes=0){
    void* ptr=nullptr;D3D12_RANGE range={0,bytes};check(b->Map(0,&range,&ptr));return ptr;
}

struct Stream:Device {
    Layer layers[40];
    unsigned original=0,expanded=0;
    static constexpr bool direct=true;
    Buf in,work,result,missG,missD,rounding;
#include "live.hpp"
#include "batch.hpp"
#include "phase.hpp"
#include "head.hpp"
#include "pipeline.hpp"
#include "cache-graph.hpp"
#include "compact.hpp"
#include "load.hpp"
#include "graph.hpp"

    Stream(const std::string& root,const std::string& profile,const std::string& source,
           unsigned hot,unsigned width,unsigned fixedCount){
        pinCount=fixedCount;compactMode=3;resident=true;deviceCache=true;
        std::ifstream counts(profile);
        require(hot<=64 && counts.good(),"profile or hot count");
        size_t planned=40ull*((hot+1)*(gateBytes+downBytes)+288*1152)+slots*(gateBytes+downBytes);
        planned+=40ull*(288*256+8192*8)*18;
        planned+=(30ull*12352+10ull*9216)*1152+40ull*2048*128*18;
        struct Entry {unsigned key,value;};
        std::vector<Entry> table(65536);
        std::ifstream lut(lutFile,std::ios::binary);
        require(lut.good(),"rounding profile missing");
        Entry e;unsigned peakProbe=0,countEntries=0;
        while(lut.read((char*)&e,sizeof(e))){
            unsigned k=(e.key*2654435761u)>>16,probe=0;
            require(e.key!=0,"invalid calibration entry");
            while(table[k].key){
                require(++probe<64,"rounding probe depth");k=(k+1)&65535;
            }
            peakProbe=std::max(peakProbe,probe);table[k]=e;countEntries++;
        }
        require(lut.eof() && lut.gcount()==0,"truncated rounding file");
        printf("rounding_entries=%u max_probe=%u\n",countEntries,peakProbe);
        constexpr unsigned logBytes=48*1024*1024+8;
        std::ifstream logFile(std::string(lutFile).substr(0,std::string(lutFile).size()-7)+"log.bin",std::ios::binary|std::ios::ate);
        require(logFile&&logFile.tellg()==std::streamoff(logBytes),"log rounding profile");
        logFile.seekg(0);
        table.resize(65536+logBytes/8);
        require(bool(logFile.read((char*)(table.data()+65536),logBytes)),"log profile read");
        require(table.size()==65536+logBytes/8&&sizeof(Entry)==8,"invalid appended table");
        lutCopy.resize(65536*8);memcpy(lutCopy.data(),table.data(),lutCopy.size());
        rounding=buffer(table.size()*8,D3D12_HEAP_TYPE_DEFAULT,dest);
        auto tmp=buffer(table.size()*8,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
        memcpy(mapped(tmp),table.data(),table.size()*8);tmp->Unmap(0,nullptr);
        begin();list->CopyResource(rounding.Get(),tmp.Get());transition(rounding,dest,srv);closeTimed();execute();
        ComPtr<IDXGIFactory4> factory;ComPtr<IDXGIAdapter3> adapter;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
        check(factory->EnumAdapterByLuid(dev->GetAdapterLuid(),IID_PPV_ARGS(&adapter)));
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        check(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&info));
        planned+=40ull*(288*256+8192*8)*18+286064640+32*1024*1024+extraWork*4;
        planned+=(width-1)*4ull*(8*stride+extraWork);
        constexpr size_t reserve=640ull<<20,unit=40ull*(gateBytes+downBytes);
        original=hot;
        require(info.Budget>=info.CurrentUsage+planned+reserve,"insufficient budget for control");
        size_t more=(info.Budget-info.CurrentUsage-planned-reserve)/unit;
        expanded=original+unsigned(std::min<size_t>(more,256-original));
        if(resident){
            require(expanded<=253,"resident hot budget");
            constexpr uint64_t oneIn=(8*8192+(257+extraInput)*4+65535ull)&~65535ull;
            const uint64_t oldBytes=40ull*std::min(width,8u)*oneIn;
            const uint64_t graphBytes=compactMode?40ull*(oneIn+std::min(width,16u)*dynamicBytes):oldBytes;
            const uint64_t before=info.CurrentUsage+planned+(expanded-original)*unit-64ull*(gateBytes+downBytes)+graphBytes+(384ull<<20);
            require(info.Budget>=before,"insufficient budget for graph inputs");
            require(info.Budget>=before+(32ull<<20),"layout reserve");
            const unsigned bonus=unsigned((info.Budget-before-(32ull<<20))/unit);
            require(before+bonus*unit<=info.Budget&&expanded+bonus<=112,"layout budget");
            printf("compactMode=%u oldGraph=%llu dynamicStride=%llu staticLayers=%u gpuConstants=%u\n",compactMode,oldBytes,compactMode?dynamicBytes:oneIn,compactMode?40:0,unsigned(compactMode==3));
            printf("graphBytes=%llu graphBonus=%u graphRequired=%llu graphBudget=%llu\n",graphBytes,bonus,before+bonus*unit,info.Budget);
            expanded+=bonus;
        }
        hot=expanded;
        planned+=(expanded-original)*unit;
        if(resident)planned-=64ull*(gateBytes+downBytes);else planned+=64ull*(gateBytes+downBytes);
        require(info.Budget>=info.CurrentUsage+planned+(384ull<<20),"temporary GPU pool margin");
        printf("original=%u expanded=%u unit=%zu context=128 state_bytes=%zu\n",original,expanded,unit,4ull*(8*stride+extraWork));
        printf("planned_bytes=%zu budget=%llu usage=%llu hot=%u shared=1 temporary=%u\n",planned,info.Budget,info.CurrentUsage,hot,resident?0u:128u);
        require(info.Budget>info.CurrentUsage+planned+128ull*1024*1024,"insufficient local budget");
        if(deviceCache){
            require((pinCount==40||pinCount==48)&&expanded>pinCount&&expanded<=pinCount+64,"unsupported resident page count");
            pages=expanded-pinCount;expanded=hot=pinCount;
            printf("page_count=%u fixed_count=%u\n",pages,hot);
        }else printf("page_count=0 fixed_count=%u\n",hot);
        for(unsigned i=0;i<40;i++){
            auto& l=layers[i];auto prefix=root+"/layers."+std::to_string(i)+".mlp.";
            const auto idx=std::to_string(i);
            auto mix=root+"/layers."+idx+".attn_hyper_connection.";
            Bytes raw;
            append(raw,mix+"input_mix_weight_down.weight",256*256*18);
            append(raw,mix+"block_inject_weight.weight",4*256*18);
            raw.resize(288*256*18);
            l.mixDown=weights(raw,256);
            raw.clear();
            append(raw,mix+"input_mix_weight_up.weight",8192*8*18);
            l.mixUp=weights(raw,8);
            const auto stem=root+"/layers."+idx+".";
            raw.clear();
            if(i%4==3){
                append(raw,stem+"self_attn.q_proj.weight",8192*1152);
                append(raw,stem+"self_attn.k_proj.weight",512*1152);
                append(raw,stem+"self_attn.v_proj.weight",512*1152);
            }else{
                append(raw,stem+"linear_attn.in_proj_qkv.weight",8192*1152);
                append(raw,stem+"linear_attn.in_proj_z.weight",4096*1152);
                append(raw,stem+"linear_attn.in_proj_a.weight",32*1152);
                append(raw,stem+"linear_attn.in_proj_b.weight",32*1152);
            }
            l.projRows=unsigned(raw.size()/1152);
            l.inputProj=weights(raw,64);
            raw.clear();
            append(raw,stem+(i%4==3?"self_attn.o_proj.weight":"linear_attn.out_proj.weight"),2048*128*18);
            l.outputProj=weights(raw,128);
            l.index=i;
            append(l.params,liveDir+"params."+idx,4*(16384+(i%4==3?512:linearWeights)));
            loadMix(stem+"mlp_hyper_connection.",l.mlpDown,l.mlpUp,true);
            l.gateFile.open(prefix+"experts.gate_up_proj");
            l.downFile.open(prefix+"experts.down_proj");
            std::array<unsigned,256> rank{},freq{};
            for(auto& n:freq)require(bool(counts>>n),"profile length");
            std::iota(rank.begin(),rank.end(),0);
            std::stable_sort(rank.begin(),rank.end(),[&](unsigned a,unsigned b){return freq[a]>freq[b];});
            Bytes gate,g(hot*gateBytes),d(hot*downBytes);
            append(gate,prefix+"gate.weight",256*1152);
            append(gate,prefix+"shared_expert_gate.weight",1152);
            gate.resize(288*1152);l.gate=weights(gate,64);
            l.map.fill(UINT_MAX);
            fixedBatch(l,hot,rank,g,d);
            l.map[256]=hot;
            append(g,prefix+"shared_expert.gate_proj.weight",gateBytes/2);
            append(g,prefix+"shared_expert.up_proj.weight",gateBytes/2);
            append(d,prefix+"shared_expert.down_proj.weight",downBytes);
            l.up=weights(g,64);l.down=weights(d,16);
        }
        in=buffer(8*8192+(257+extraInput)*4,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
        work=buffer((8*stride+extraWork)*4,D3D12_HEAP_TYPE_DEFAULT,uav);
        result=buffer(vocab*4,D3D12_HEAP_TYPE_READBACK,dest);
        initLive(root,source);
        missG=layers[0].gate;missD=layers[0].gate;
        loadMappedExperts(adapter.Get(),width);
        check(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&info));
        printf("local_usage_after_init=%llu budget=%llu\n",info.CurrentUsage,info.Budget);
    }

    unsigned pairMode=0,packedUp=0,packedDown=0;
    unsigned selectMode=0,selectCount=0;
    unsigned variantQ4=0,gateRows=0,downRows=0,allExperts=0;
    void graph(Layer& l,unsigned n,bool route,bool early,bool recording){
        require(recording&&!early,"full device graph required");
        list->SetComputeRootSignature(root.Get());bindConstants(l);
        list->SetComputeRootShaderResourceView(4,rounding->GetGPUVirtualAddress());
        list->SetComputeRootShaderResourceView(1,in->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(2,work->GetGPUVirtualAddress());
        unsigned groups[]={16,3,1,8,4,16,16};
        if(route)liveGraph(l);
        for(unsigned k=route?0:3;k<(route?3u:early?6u:7u);k++){
            if(k==6)beforeMerge(l,n);
            bool altRouter=k==1&&(config&2);
            if(altRouter){routerCalls+=phaseWidth?phaseWidth:n;groups[k]=17;}
            unsigned kernel=altRouter?32:k;
            if(k==3){
                allExperts++;
                if(variantQ4&1){kernel=36;groups[k]=64;gateRows++;}
            }
            if(k==5&&(variantQ4&2)){kernel=37;groups[k]=128;downRows++;}
            if(deviceCache&&(k==3||k==5)){
                require(kernel==36||kernel==37,"unexpected expert kernel");
                ++stageCounts[kernel];
                if(fusion&2){
                    if(k==3)++gateLaunch;else ++downLaunch;
                    const bool packed=(pairMode&(k==3?1:2))!=0;
                    if(packed){if(k==3)++packedUp;else ++packedDown;}
                    list->SetPipelineState(stages[packed&&expertSwitch?(k==3?90:91):(k==3?43:44)+(packed?7:0)].Get());
                }else list->SetPipelineState(stages[kernel+4].Get());
                list->SetComputeRootUnorderedAccessView(5,l.pageStore->GetGPUVirtualAddress());
            }else if(kernel==32&&pairedProjections){
                ++stageCounts[32];++dualRouter;groups[k]=129;
                list->SetPipelineState(stages[57].Get());
            }else if(kernel==2&&selectMode){
                ++stageCounts[2];++selectCount;
                list->SetPipelineState(stages[45].Get());
            }else list->SetPipelineState(pso(kernel));
            auto w=k==5?l.down.Get():k==3?l.up.Get():l.gate.Get();
            list->SetComputeRootShaderResourceView(0,w->GetGPUVirtualAddress());
            if(resident&&(k==3||k==5))list->SetComputeRootShaderResourceView(3,l.uploadSlots->GetGPUVirtualAddress()+(k==5?uint64_t(coldSize)*gateBytes:0));
            else list->SetComputeRootShaderResourceView(3,(k==5?missD:missG)->GetGPUVirtualAddress());
            const bool assist=split(n);
            if(assist&&k>=3){
                constexpr unsigned local[]={104,106,105,102};
                list->SetPipelineState(stages[expertSwitch?local[k-3]:99+(k-3)].Get());
                if(k==6)list->SetComputeRootShaderResourceView(3,sideUpload->GetGPUVirtualAddress());
            }
            if(phaseWidth){dispatchPhase(groups[k]);stamp(kernel);continue;}
            const bool background=k==3&&deferDown;
            if(background){
                require(deviceCache&&kernel==36&&fusion==7&&pairMode==3,"missing packed gate");
                // Down-plane writes do not alias gates. Finish both before consuming either.
                list->SetPipelineState(stages[53].Get());
                list->Dispatch(24,std::min(8*n,pages),1);
                ++downFills;if(pipeMode)++lateCalls;list->SetPipelineState(stages[assist?(expertSwitch?104:99):expertSwitch?(pipeMode?97:90):(pipeMode?66:50)].Get());
            }
            list->Dispatch(groups[k],n,k>=3&&k<=5?9:1);
            D3D12_RESOURCE_BARRIER b={};b.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;b.UAV.pResource=background?nullptr:work.Get();
            list->ResourceBarrier(1,&b);stamp(kernel);
        }

        if(!route)scatter(n);
    }
};
#include "generate.hpp"
