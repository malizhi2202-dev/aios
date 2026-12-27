#pragma once
// AIOS GPU-First V2. Q4 device, command queue, and shader bindings.
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "pack.h"
#include "router.h"
#include "select8.h"
#include "gateup.h"
#include "middle.h"
#include "down.h"
#include "merge.h"
#include "normalizeStreams.h"
#include "packStreams.h"
#include "mixDown.h"
#include "mixUp.h"
#include "packAttention.h"
#include "attentionIn.h"
#include "attentionOut.h"
#include "convQkv.h"
#include "deltaStep.h"
#include "packLinear.h"
#include "embedLive.h"
#include "plePack.h"
#include "pleProject.h"
#include "pleNormalize.h"
#include "pleGate.h"
#include "pleValueNorm.h"
#include "pleInject.h"
#include "fullQK.h"
#include "fullAttend.h"
#include "fullAttendFast.h"
#include "mixWide.h"
#include "cacheRank.h"
#include "fillGate24.h"
#include "fillDown24.h"
#include "packedGate.h"
#include "packedDown.h"
#include "tileProjection.h"
#include "tilePack.h"
#include "tileStreams.h"
#include "tileMlp.h"
#include "selectWave.h"
#include "mixStreams4.h"
#include "dualGate.h"
#include "dualDown.h"
#include "cachePlan.h"
#include "cacheFill.h"
#include "cachedGate.h"
#include "cachedDown.h"
#include "gateFour.h"
#include "downFour.h"
#include "inFour.h"
#include "routerQ4.h"
#include "attentionOutQ4.h"
#include "mixFour.h"
#include "injectLive.h"
#include "mlpNorm.h"
#include "headLive.h"
#include "greedyLive.h"
#include "projInDual.h"
#include "projOutDual.h"
#include "routerPair.h"
#include "batchNorm.h"
#include "batchPack.h"
#include "batchMix.h"
#include "batchUp.h"
#include "batchProjection.h"
#include "batchHead.h"
#include "batchArgmax.h"
using Microsoft::WRL::ComPtr;
using Buf=ComPtr<ID3D12Resource>;
using Bytes=std::vector<unsigned char>;
constexpr unsigned stride=34816, output=32000;
void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
void check(HRESULT hr){
    if(FAILED(hr)){fprintf(stderr,"D3D12=%08lx\n",hr);throw std::runtime_error("DX12");}
}
void append(Bytes& v,const std::string& file,size_t n){
    std::ifstream f(file,std::ios::binary|std::ios::ate);
    require(f && f.tellg()==std::streamoff(n),file.c_str());
    auto start=v.size();
    // The two small, row-major matrices must be zero padded and interleaved.
    unsigned rows=file.find("block_inject_weight.weight")!=std::string::npos?4:
                  file.find("shared_expert_gate.weight")!=std::string::npos?1:0;
    if(rows){
        unsigned blocks=rows==4?256:64;
        require(n==rows*blocks*18,"small dimensions");
        Bytes buf(n);f.seekg(0);require(bool(f.read((char*)buf.data(),n)),"short Q4 read");
        v.resize(start+blocks*288);
        for(unsigned r=0;r<rows;r++)for(unsigned b=0;b<blocks;b++){
            auto input=buf.data()+18*(r*blocks+b),dst=v.data()+start+b*288;
            memcpy(dst+2*r,input,2);
            for(unsigned i=0;i<32;i++)dst[32+(i/4)*32+4*r+i%4]=(input[2+i%16]>>(4*(i/16)))&15;
        }
        return;
    }
    v.resize(start+n);
    f.seekg(0); require(bool(f.read((char*)v.data()+start,n)),"short read");
}
struct Device {
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> q;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> stages[65];unsigned stageCounts[38]={};
    ID3D12PipelineState* pso(unsigned k){stageCounts[k]++;return stages[k].Get();}
    UINT64 seq=0;
    HANDLE event=nullptr;
    Device(){
        ComPtr<IDXGIFactory6> factory; ComPtr<IDXGIAdapter1> adapter;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
        check(factory->EnumAdapterByGpuPreference(0,DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,IID_PPV_ARGS(&adapter)));
        DXGI_ADAPTER_DESC1 desc{};check(adapter->GetDesc1(&desc));
        require(!(desc.Flags&DXGI_ADAPTER_FLAG_SOFTWARE),"hardware required");
        printf("adapter=%ls dedicated_MiB=%zu\n",desc.Description,desc.DedicatedVideoMemory>>20);
        check(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_12_0,IID_PPV_ARGS(&dev)));
        D3D12_COMMAND_QUEUE_DESC qc={D3D12_COMMAND_LIST_TYPE_COMPUTE};
        check(dev->CreateCommandQueue(&qc,IID_PPV_ARGS(&q)));
        check(dev->CreateCommandAllocator(qc.Type,IID_PPV_ARGS(&alloc)));
        check(dev->CreateCommandList(0,qc.Type,alloc.Get(),nullptr,IID_PPV_ARGS(&list)));
        check(list->Close());
        check(dev->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)));
        D3D12_ROOT_PARAMETER p[8]={};
        for(unsigned i=0;i<3;i++){
            p[i].ParameterType=i==2?D3D12_ROOT_PARAMETER_TYPE_UAV:D3D12_ROOT_PARAMETER_TYPE_SRV;
            p[i].Descriptor.ShaderRegister=i%2;
        }
        p[3].ParameterType=D3D12_ROOT_PARAMETER_TYPE_SRV;
        p[3].Descriptor.ShaderRegister=2;
        p[4].ParameterType=D3D12_ROOT_PARAMETER_TYPE_SRV;
        p[4].Descriptor.ShaderRegister=3;
        p[5].ParameterType=D3D12_ROOT_PARAMETER_TYPE_UAV;p[5].Descriptor.ShaderRegister=1;
        p[6].ParameterType=D3D12_ROOT_PARAMETER_TYPE_SRV;p[6].Descriptor.ShaderRegister=4;
        D3D12_DESCRIPTOR_RANGE outputs={D3D12_DESCRIPTOR_RANGE_TYPE_UAV,16,2,0,0};
        p[7].ParameterType=D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        p[7].DescriptorTable={1,&outputs};
        D3D12_ROOT_SIGNATURE_DESC rs={8,p};
        ComPtr<ID3DBlob> blob;
        check(D3D12SerializeRootSignature(&rs,D3D_ROOT_SIGNATURE_VERSION_1,&blob,nullptr));
        check(dev->CreateRootSignature(0,blob->GetBufferPointer(),blob->GetBufferSize(),IID_PPV_ARGS(&root)));
        D3D12_SHADER_BYTECODE code[]={{kpack,sizeof(kpack)},{krouter,sizeof(krouter)},
          {kselect8,sizeof(kselect8)},{kgateup,sizeof(kgateup)},{kmiddle,sizeof(kmiddle)},
          {kdown,sizeof(kdown)},{kmerge,sizeof(kmerge)},
          {knormalizeStreams,sizeof(knormalizeStreams)},{kpackStreams,sizeof(kpackStreams)},
          {kmixDown,sizeof(kmixDown)},{kmixUp,sizeof(kmixUp)},
          {kpackAttention,sizeof(kpackAttention)},{kattentionIn,sizeof(kattentionIn)},
          {kattentionOut,sizeof(kattentionOut)},
          {kconvQkv,sizeof(kconvQkv)},{kdeltaStep,sizeof(kdeltaStep)},{kpackLinear,sizeof(kpackLinear)},
          {kembedLive,sizeof(kembedLive)},
          {kplePack,sizeof(kplePack)},
          {kpleProject,sizeof(kpleProject)},
          {kpleNormalize,sizeof(kpleNormalize)},
          {kpleGate,sizeof(kpleGate)},
          {kpleValueNorm,sizeof(kpleValueNorm)},
          {kpleInject,sizeof(kpleInject)},
          {kfullQK,sizeof(kfullQK)},
          {kfullAttend,sizeof(kfullAttend)},
          {kinjectLive,sizeof(kinjectLive)},
          {kmlpNorm,sizeof(kmlpNorm)},
          {kheadLive,sizeof(kheadLive)},
          {kgreedyLive,sizeof(kgreedyLive)},
          {kfullAttendFast,sizeof(kfullAttendFast)},{kmixWide,sizeof(kmixWide)},{krouterQ4,sizeof(krouterQ4)},{kattentionOutQ4,sizeof(kattentionOutQ4)},{kmixFour,sizeof(kmixFour)},{kinFour,sizeof(kinFour)},{kgateFour,sizeof(kgateFour)},{kdownFour,sizeof(kdownFour)},{kcachePlan,sizeof(kcachePlan)},{kcacheFill,sizeof(kcacheFill)},{kcachedGate,sizeof(kcachedGate)},{kcachedDown,sizeof(kcachedDown)},{kmixStreams4,sizeof(kmixStreams4)},{kdualGate,sizeof(kdualGate)},{kdualDown,sizeof(kdualDown)},{kselectWave,sizeof(kselectWave)},{ktileProjection,sizeof(ktileProjection)},{ktilePack,sizeof(ktilePack)},{ktileStreams,sizeof(ktileStreams)},{ktileMlp,sizeof(ktileMlp)},{kpackedGate,sizeof(kpackedGate)},{kpackedDown,sizeof(kpackedDown)},{kfillGate24,sizeof(kfillGate24)},{kfillDown24,sizeof(kfillDown24)},{kcacheRank,sizeof(kcacheRank)},
          {kprojInDual,sizeof(kprojInDual)},
          {kprojOutDual,sizeof(kprojOutDual)},
          {krouterPair,sizeof(krouterPair)},
          {kbatchNorm,sizeof(kbatchNorm)},
          {kbatchPack,sizeof(kbatchPack)},
          {kbatchMix,sizeof(kbatchMix)},
          {kbatchUp,sizeof(kbatchUp)},
          {kbatchProjection,sizeof(kbatchProjection)},
          {kbatchHead,sizeof(kbatchHead)},
          {kbatchArgmax,sizeof(kbatchArgmax)},
        };
        static_assert(sizeof(code)/sizeof(code[0])==sizeof(stages)/sizeof(stages[0]));
        for(unsigned i=0;i<sizeof(code)/sizeof(code[0]);i++){
            D3D12_COMPUTE_PIPELINE_STATE_DESC ps={};ps.pRootSignature=root.Get();ps.CS=code[i];
            check(dev->CreateComputePipelineState(&ps,IID_PPV_ARGS(&stages[i])));
        }
        event=CreateEventW(nullptr,FALSE,FALSE,nullptr);require(event,"event");
    }
    ~Device(){if(event)CloseHandle(event);}
    Buf buffer(size_t bytes,D3D12_HEAP_TYPE heap,D3D12_RESOURCE_STATES state){
        D3D12_HEAP_PROPERTIES hp={heap};D3D12_RESOURCE_DESC d={};
        d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;d.Width=bytes;d.Height=1;d.DepthOrArraySize=1;
        d.MipLevels=1;d.SampleDesc.Count=1;d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if(state==D3D12_RESOURCE_STATE_UNORDERED_ACCESS)d.Flags=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        Buf b;check(dev->CreateCommittedResource(&hp,D3D12_HEAP_FLAG_NONE,&d,state,nullptr,IID_PPV_ARGS(&b)));return b;
    }

#include "timing.hpp"
    void begin(){check(alloc->Reset());check(list->Reset(alloc.Get(),nullptr));stamp();}
    uint64_t submissions=0;
    void submit(ID3D12CommandList* recorded=nullptr){
        ++submissions;
        ID3D12CommandList* lists[]={recorded?recorded:list.Get()};q->ExecuteCommandLists(1,lists);
        check(q->Signal(fence.Get(),++seq));
    }
    void finish(){
        if(fence->GetCompletedValue()==seq)return;
        check(fence->SetEventOnCompletion(seq,event));
        DWORD reason=WaitForSingleObject(event,30000);
        if(reason!=WAIT_OBJECT_0||fence->GetCompletedValue()!=seq){
            fprintf(stderr,"wait=%lu failure=0x%08lx\n",reason,dev->GetDeviceRemovedReason());
            require(false,"GPU device failure");
        }
    }
    void execute(ID3D12CommandList* recorded=nullptr){submit(recorded);finish();}
    void transition(Buf& b,D3D12_RESOURCE_STATES from,D3D12_RESOURCE_STATES to){
        D3D12_RESOURCE_BARRIER r={};r.Transition={b.Get(),0,from,to};list->ResourceBarrier(1,&r);
    }
    Buf weights(const Bytes& raw,unsigned blocks){
        // Padded Q4 weights are already in native 16-row tiles.
        size_t group=16*blocks*18;
        require(raw.size()%group==0,"Q4 dimensions");
        auto gpu=buffer(raw.size(),D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COPY_DEST);
        auto up=buffer(raw.size(),D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
        void* dst=nullptr;D3D12_RANGE empty={};check(up->Map(0,&empty,&dst));
        memcpy(dst,raw.data(),raw.size());
        up->Unmap(0,nullptr);
        begin();list->CopyResource(gpu.Get(),up.Get());
        transition(gpu,D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        check(list->Close());execute();return gpu;
    }
};
