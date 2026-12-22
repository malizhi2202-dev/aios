// Windows-only experiment. All GPU work goes through one D3D12 compute queue.
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include "stripe.h"
#include "head8.h"
#include "compact8.h"
#include "head6.h"
#include "draft8.h"
using Microsoft::WRL::ComPtr;
using Buffer = ComPtr<ID3D12Resource>;
static void check(HRESULT hr) {
    if (FAILED(hr)) {
        fprintf(stderr,"D3D12 HRESULT=0x%08lx\n",hr);
        throw hr;
    }
}
struct Backend {
    ComPtr<IDXGIAdapter3> local;
    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> cmd;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> shader,head8,draft8,head6,compact8;
    ComPtr<ID3D12Fence> fence;
    HANDLE event = nullptr;
    uint64_t seq=0;
    Buffer input, output, readback, upload;
    Buffer middle;
    size_t pending=0;
    std::vector<Buffer> weights;
    static constexpr size_t MiB=1<<20;
    static constexpr size_t capacity=16*MiB;
    LONGLONG pollTicks=0;
    uint64_t polls=0, ready=0;
    ~Backend(){
        if(pollTicks && polls)
            fprintf(stderr,"hot_poll_us=400 attempts=%llu ready=%llu\n",polls,ready);
        if(event) CloseHandle(event);
    }
    Buffer buffer(size_t size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state) {
        D3D12_HEAP_PROPERTIES props={heap};
        D3D12_RESOURCE_DESC desc={};
        desc.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width=size; desc.Height=desc.DepthOrArraySize=desc.MipLevels=1;
        desc.SampleDesc.Count=1; desc.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if(state==D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
            desc.Flags=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        Buffer b;
        check(dev->CreateCommittedResource(&props,D3D12_HEAP_FLAG_NONE,&desc,state,nullptr,IID_PPV_ARGS(&b)));
        return b;
    }
    void init() {
        char opt[2]={};
        if(GetEnvironmentVariableA("AIOS_LAB_HOT_POLL",opt,sizeof(opt))==1 && opt[0]=='1'){
            LARGE_INTEGER freq;
            if(!QueryPerformanceFrequency(&freq)) throw E_FAIL;
            pollTicks=freq.QuadPart/2500;
        }
        ComPtr<IDXGIFactory6> factory;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
        ComPtr<IDXGIAdapter1> adapter;
        check(factory->EnumAdapterByGpuPreference(0,DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,IID_PPV_ARGS(&adapter)));
        check(adapter.As(&local));
        DXGI_ADAPTER_DESC1 desc={};
        check(adapter->GetDesc1(&desc));
        if(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) throw E_FAIL;
        check(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_12_0,IID_PPV_ARGS(&dev)));
        D3D12_FEATURE_DATA_SHADER_MODEL sm={D3D_SHADER_MODEL_6_4};
        check(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL,&sm,sizeof(sm)));
        if(sm.HighestShaderModel<D3D_SHADER_MODEL_6_4) throw E_FAIL;
        fprintf(stderr,"dx12_device=%ls dedicated_mib=%zu shader=cs_6_4\n",desc.Description,desc.DedicatedVideoMemory/MiB);
        D3D12_COMMAND_QUEUE_DESC q={D3D12_COMMAND_LIST_TYPE_COMPUTE};
        check(dev->CreateCommandQueue(&q,IID_PPV_ARGS(&queue)));
        check(dev->CreateCommandAllocator(q.Type,IID_PPV_ARGS(&alloc)));
        check(dev->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence)));
        event=CreateEventW(nullptr,FALSE,FALSE,nullptr);
        if(!event) throw E_FAIL;
        D3D12_ROOT_PARAMETER p[4]={};
        p[0].ParameterType=p[1].ParameterType=D3D12_ROOT_PARAMETER_TYPE_SRV;
        p[1].Descriptor.ShaderRegister=1;
        p[2].ParameterType=D3D12_ROOT_PARAMETER_TYPE_UAV;
        p[3].ParameterType=D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        p[3].Constants.Num32BitValues=3;
        D3D12_ROOT_SIGNATURE_DESC rs={4,p};
        ComPtr<ID3DBlob> blob;
        check(D3D12SerializeRootSignature(&rs,D3D_ROOT_SIGNATURE_VERSION_1,&blob,nullptr));
        check(dev->CreateRootSignature(0,blob->GetBufferPointer(),blob->GetBufferSize(),IID_PPV_ARGS(&root)));
        D3D12_COMPUTE_PIPELINE_STATE_DESC ps={};
        ps.pRootSignature=root.Get(); ps.CS={kShader,sizeof(kShader)};
        check(dev->CreateComputePipelineState(&ps,IID_PPV_ARGS(&shader)));
        check(dev->CreateCommandList(0,q.Type,alloc.Get(),nullptr,IID_PPV_ARGS(&cmd)));
        ps.CS={kHead8,sizeof(kHead8)};
        check(dev->CreateComputePipelineState(&ps,IID_PPV_ARGS(&head8)));
        check(cmd->Close());
        input=buffer(2*MiB,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
        output=buffer(capacity,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        readback=buffer(capacity,D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST);
        upload=buffer(288*MiB,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
    }
    void begin(){
        if(pending) throw E_FAIL;
        check(alloc->Reset());
        check(cmd->Reset(alloc.Get(),shader.Get()));
    }
    void submit(){
        check(cmd->Close());
        ID3D12CommandList* list[]={cmd.Get()};
        queue->ExecuteCommandLists(1,list);
        check(queue->Signal(fence.Get(),++seq));
    }
    void wait(bool expert=false){ submit(); complete(expert); }
    void complete(bool expert){
        // Register the event only after polling to avoid stale signals.
        if(expert && pollTicks){
            ++polls;
            LARGE_INTEGER start, now;
            QueryPerformanceCounter(&start);
            do {
                const auto value=fence->GetCompletedValue();
                if(value==UINT64_MAX) throw E_FAIL;
                if(value>=seq){ ++ready; return; }
                YieldProcessor();
                QueryPerformanceCounter(&now);
            } while(now.QuadPart-start.QuadPart<pollTicks);
        }
        check(fence->SetEventOnCompletion(seq,event));
        if(WaitForSingleObject(event,INFINITE)!=WAIT_OBJECT_0 || fence->GetCompletedValue()==UINT64_MAX)
            throw E_FAIL;
    }
    void barrier(Buffer& b,D3D12_RESOURCE_STATES before,D3D12_RESOURCE_STATES after){
        D3D12_RESOURCE_BARRIER r={};
        r.Transition={b.Get(),D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,before,after};
        cmd->ResourceBarrier(1,&r);
    }
    static void write(Buffer& dest,const void* src,size_t len) {
        void* ptr=nullptr;
        D3D12_RANGE empty={0,0}, written={0,len};
        check(dest->Map(0,&empty,&ptr));
        memcpy(ptr,src,len);
        dest->Unmap(0,&written);
    }
};
#define API extern "C" __declspec(dllexport)
API Backend* dx_create(){
    Backend* b=nullptr;
    try { b=new Backend; b->init(); return b; }
    catch(...){ delete b; return nullptr; }
}
API void dx_destroy(Backend* b){
    if(b && b->pending)try{b->complete(false);}catch(...){}
    delete b;
}
// Keep one staging buffer only while uploading the permanent Q8 weights.
API size_t dx_room(Backend* b){
    DXGI_QUERY_VIDEO_MEMORY_INFO info={};
    if(FAILED(b->local->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&info))
        || info.Budget<=info.CurrentUsage)return 0;
    return size_t(info.Budget-info.CurrentUsage);
}
API void dx_seal(Backend* b){b->upload.Reset();}
API int dx_cache(Backend* b,const void* src,size_t n){
    if(!b->upload || !n || n>576*Backend::MiB) return -1;
    try {
        Buffer w=b->buffer(n,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COPY_DEST);
        constexpr size_t chunk=288*Backend::MiB;
        for(size_t off=0;off<n;off+=chunk){
            size_t len=n-off>chunk ? chunk : n-off;
            Backend::write(b->upload,static_cast<const uint8_t*>(src)+off,len);
            b->begin();
            b->cmd->CopyBufferRegion(w.Get(),off,b->upload.Get(),0,len);
            if(off+len==n)
                b->barrier(w,D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            b->wait();
        }
        b->weights.push_back(w);
        return int(b->weights.size()-1);
    } catch(...){return -1;}
}
static int run_projection(Backend* b,int key,const unsigned char* const* slices,unsigned count,
               const uint32_t* x,unsigned batch,unsigned rows,unsigned blocks,
               unsigned reduce,void* result,bool q6,bool defer=false){
    if(!b || b->pending || !x || (!defer && !result))return -1;
    if(q6 && (key<0 || rows!=151936 || (blocks!=4 && blocks!=10) ||
              batch>8 || reduce>1 || !x || !result)) return -1;
    const unsigned gsq=(reduce==18 || reduce==21)?reduce:0;
    if(gsq && (q6 || key<0 || !x || !result || batch>128 ||
       !((rows==512 && blocks==8) || (rows==2048 && blocks==2))))return -1;
    const bool q8=!gsq && (reduce & 2)!=0;
    const bool compact=reduce==6;
    if(compact && (q6 || defer))return -1;
    const bool draft=q8 && rows==40960;
    reduce = gsq ? 0 : (reduce & 1);
    if(q8){
        bool vocab=rows==248320 && blocks==64 && batch<=16;
        bool expert=!reduce && batch<=128 &&
                    ((rows==1024 && blocks==64) || (rows==2048 && blocks==16));
        if(compact && !expert)return -1;
        bool dense=!reduce && (rows==8192 || (defer && rows==9728)) && blocks==64 && batch<=16;
        if(key<0 || (!vocab && !expert && !dense && !(draft && !reduce && blocks==64 && batch==1)))return -1;
    }
    // The draft reads two ranges of the full resident Q8 head, always slot zero.
    const size_t mat=size_t(draft?248320:rows)*blocks*(gsq?(gsq==18?100:112):q6?276:compact?34:q8?36:18);
    const size_t stride=blocks*(gsq?256:q6?128:q8?17:10)+1;
    const size_t n=size_t(batch)*stride*4;
    const size_t bytes=size_t(batch)*rows*(reduce?8:4)/(reduce?128:1);
    if(!rows || rows%16 || !blocks || !batch || bytes>Backend::capacity || n>2*Backend::MiB ||
       (reduce && rows%128) || (key<0 && (!count || mat*count>288*Backend::MiB))) return -1;
    try {
        auto w=b->upload.Get();
        D3D12_RANGE empty={0,0};
        if(key<0){
            if(!w)return -1;
            void* dst=nullptr;
            check(w->Map(0,&empty,&dst));
            for(unsigned i=0;i<count;++i)
                memcpy(static_cast<uint8_t*>(dst)+i*mat,slices[i],mat);
            D3D12_RANGE written={0,count*mat};
            w->Unmap(0,&written);
        } else {
            w=b->weights.at(key).Get();
            const auto raw=w->GetDesc().Width;
            if(gsq && raw!=2048+mat*256)return -1;
            // A fused linear projection may dispatch the QKV prefix alone.
            // The prefix begins at byte zero and accepts only slot zero.
            const bool prefix=defer && q8 && rows==8192 && blocks==64 && raw==9728ull*64*36;
            const auto width=prefix?mat:raw-(gsq?2048:0);
            if((draft || q6) && width!=mat)return -1;
            if(!mat || width%mat || width/mat>256) return -1;
            if(!q6)for(unsigned i=0;i<batch;++i) if(x[i*stride]>=width/mat) return -1;
        }
        if(q6 && !b->head6){
            D3D12_COMPUTE_PIPELINE_STATE_DESC ps={};
            ps.pRootSignature=b->root.Get();
            ps.CS={kHead6,sizeof(kHead6)};
            check(b->dev->CreateComputePipelineState(&ps,IID_PPV_ARGS(&b->head6)));
        }
        if(compact && !b->compact8){
            D3D12_COMPUTE_PIPELINE_STATE_DESC ps={};
            ps.pRootSignature=b->root.Get();
            ps.CS={kCompact8,sizeof(kCompact8)};
            check(b->dev->CreateComputePipelineState(&ps,IID_PPV_ARGS(&b->compact8)));
        }
        if(draft && !b->draft8){
            D3D12_COMPUTE_PIPELINE_STATE_DESC ps={};
            ps.pRootSignature=b->root.Get();
            ps.CS={kDraft8,sizeof(kDraft8)};
            check(b->dev->CreateComputePipelineState(&ps,IID_PPV_ARGS(&b->draft8)));
        }
        Backend::write(b->input,x,n);
        b->begin();
        auto c=b->cmd.Get();
        if(q8 || gsq)c->SetPipelineState(compact?b->compact8.Get():draft?b->draft8.Get():b->head8.Get());
        if(q6)c->SetPipelineState(b->head6.Get());
        c->SetComputeRootSignature(b->root.Get());
        c->SetComputeRootShaderResourceView(0,w->GetGPUVirtualAddress());
        c->SetComputeRootShaderResourceView(1,b->input->GetGPUVirtualAddress());
        c->SetComputeRootUnorderedAccessView(2,b->output->GetGPUVirtualAddress());
        unsigned params[]={rows,blocks,gsq?gsq:reduce};
        c->SetComputeRoot32BitConstants(3,3,params,0);
        c->Dispatch((rows+127)/128,batch,1);
        b->barrier(b->output,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE);
        c->CopyBufferRegion(b->readback.Get(),0,b->output.Get(),0,bytes);
        b->barrier(b->output,D3D12_RESOURCE_STATE_COPY_SOURCE,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if(defer){ b->submit(); b->pending=bytes; return 0; }
        b->wait(gsq || (q8 && !draft && rows!=248320));
        void* data=nullptr;
        D3D12_RANGE read={0,bytes};
        check(b->readback->Map(0,&read,&data));
        memcpy(result,data,bytes);
        b->readback->Unmap(0,&empty);
        return 0;
    } catch(...){return -1;}
}
API int dx_run_v3(Backend* b,int key,const unsigned char* const* slices,unsigned count,
               const uint32_t* x,unsigned batch,unsigned rows,unsigned blocks,
               unsigned reduce,void* result){
    if(reduce>3 && reduce!=6)return -1;
    return run_projection(b,key,slices,count,x,batch,rows,blocks,reduce,result,false);
}
API int dx_dense_start(Backend* b,int key,const uint32_t* x,unsigned n){
    return run_projection(b,key,nullptr,0,x,n,8192,64,2,nullptr,false,true);
}
API int dx_dense_rows_start(Backend* b,int key,const uint32_t* x,unsigned n,unsigned rows){
    if(rows!=8192 && rows!=9728)return -1;
    return run_projection(b,key,nullptr,0,x,n,rows,64,2,nullptr,false,true);
}
API int dx_dense_rows_finish(Backend* b,uint32_t* out,unsigned n,unsigned rows){
    if((rows!=8192 && rows!=9728) || !b || !out || !n || n>16 || b->pending!=n*rows*4)return -1;
    try{
        b->complete(true);
        D3D12_RANGE range={0,b->pending},empty={0,0};
        void* ptr=nullptr;
        check(b->readback->Map(0,&range,&ptr));
        memcpy(out,ptr,b->pending);
        b->readback->Unmap(0,&empty);
        b->pending=0;
        return 0;
    }catch(...){return -1;}
}
API int dx_dense_finish(Backend* b,uint32_t* out,unsigned n){
    return dx_dense_rows_finish(b,out,n,8192);
}
// One list and one readback. Copy the packed intermediate on-device to
// reuse the exact same projection kernel and avoid SRV/UAV aliasing.
API int dx_hot_chain(Backend* b,int gate,int down,const uint32_t* x,unsigned n,uint32_t* out){
    if(!b || b->pending || !x || !out || !n || n>128 || gate<0 || down<0)return -1;
    try {
        auto g=b->weights.at(gate).Get(), d=b->weights.at(down).Get();
        constexpr size_t stride=1024*64*36;
        const auto slots=g->GetDesc().Width/stride;
        if(!slots || slots>255 || g->GetDesc().Width!=slots*stride ||
           d->GetDesc().Width!=slots*(stride/2))return -1;
        for(unsigned i=0;i<n;++i)if(x[i*1089]>=slots)return -1;
        constexpr auto dst=D3D12_RESOURCE_STATE_COPY_DEST;
        constexpr auto src=D3D12_RESOURCE_STATE_COPY_SOURCE;
        constexpr auto srv=D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        constexpr auto uav=D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        if(!b->middle)b->middle=b->buffer(128*273*4,D3D12_HEAP_TYPE_DEFAULT,dst);
        Backend::write(b->input,x,n*1089*4);
        b->begin();
        auto c=b->cmd.Get();
        c->SetPipelineState(b->head8.Get());
        c->SetComputeRootSignature(b->root.Get());
        c->SetComputeRootUnorderedAccessView(2,b->output->GetGPUVirtualAddress());
        auto dispatch=[&](ID3D12Resource* w, Buffer& input,unsigned rows,unsigned blocks,unsigned op){
            unsigned params[]={rows,blocks,op};
            c->SetComputeRootShaderResourceView(0,w->GetGPUVirtualAddress());
            c->SetComputeRootShaderResourceView(1,input->GetGPUVirtualAddress());
            c->SetComputeRoot32BitConstants(3,3,params,0);
            c->Dispatch(rows/128,n,1);
        };
        dispatch(g,b->input,1024,64,0);
        D3D12_RESOURCE_BARRIER dep={};
        dep.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
        dep.UAV.pResource=b->output.Get();
        c->ResourceBarrier(1,&dep);
        dispatch(g,b->input,512,0,4096);
        b->barrier(b->output,uav,src);
        c->CopyBufferRegion(b->middle.Get(),0,b->output.Get(),Backend::MiB,n*273*4);
        b->barrier(b->output,src,uav);
        b->barrier(b->middle,dst,srv);
        dispatch(d,b->middle,2048,16,0);
        b->barrier(b->middle,srv,dst);
        b->barrier(b->output,uav,src);
        const size_t bytes=n*2048*4;
        c->CopyBufferRegion(b->readback.Get(),0,b->output.Get(),0,bytes);
        b->barrier(b->output,src,uav);
        b->wait(true);
        D3D12_RANGE range={0,bytes},empty={0,0};
        void* ptr=nullptr;
        check(b->readback->Map(0,&range,&ptr));
        memcpy(out,ptr,bytes);
        b->readback->Unmap(0,&empty);
        return 0;
    }catch(...){return -1;}
}
API int dx_run_gsq(Backend* b,int key,const uint32_t* x,unsigned batch,unsigned rows,
                  unsigned blocks,unsigned type,void* result){
    if(type!=18 && type!=21)return -1;
    return run_projection(b,key,nullptr,0,x,batch,rows,blocks,type,result,false);
}
// One host submission per GSQ layer. Intermediate tensors stay in the existing
// output UAV. The diagnostic path reads all four intermediate regions as well.
API int dx_gsq_chain(Backend* b,const int* keys,const uint32_t* types,const uint32_t* x,
                     unsigned n,float* out,unsigned words) {
    if(!b || !keys || !types || !x || !out || n<1 || n>16 ||
       (words!=n*2048 && words!=491520))return -1;
    for(unsigned i=0;i<n;++i)
        for(unsigned j=0;j<8;++j)if(x[i*4112+j]>=256)return -1;
    try {
        ID3D12Resource* w[3];
        for(unsigned i=0;i<3;++i){
            if(keys[i]<0 || (types[i]!=18 && types[i]!=21))return -1;
            w[i]=b->weights.at(keys[i]).Get();
            if(w[i]->GetDesc().Width!=2048+(types[i]==18?100:112)*Backend::MiB)return -1;
        }
        Backend::write(b->input,x,n*4112*4);
        b->begin();
        auto c=b->cmd.Get();
        c->SetPipelineState(b->head8.Get());
        c->SetComputeRootSignature(b->root.Get());
        c->SetComputeRootShaderResourceView(1,b->input->GetGPUVirtualAddress());
        c->SetComputeRootUnorderedAccessView(2,b->output->GetGPUVirtualAddress());
        D3D12_RESOURCE_BARRIER dep={};
        dep.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
        dep.UAV.pResource=b->output.Get();
        for(unsigned stage=1;stage<=3;++stage){
            const unsigned rows=stage==3?2048:512;
            unsigned params[]={rows,4096/rows,types[stage-1]|(stage<<8)|(words==491520?2048u:0u)};
            c->SetComputeRootShaderResourceView(0,w[stage-1]->GetGPUVirtualAddress());
            c->SetComputeRoot32BitConstants(3,3,params,0);
            c->Dispatch(rows/128,n*8,1);
            c->ResourceBarrier(1,&dep);
        }
        unsigned fold[]={2048,0,1024};
        c->SetComputeRoot32BitConstants(3,3,fold,0);
        c->Dispatch(16,n,1);
        b->barrier(b->output,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE);
        c->CopyBufferRegion(b->readback.Get(),0,b->output.Get(),0,words*4);
        b->barrier(b->output,D3D12_RESOURCE_STATE_COPY_SOURCE,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        b->wait(true);
        D3D12_RANGE range={0,words*4},empty={0,0};
        void* ptr=nullptr;
        check(b->readback->Map(0,&range,&ptr));
        memcpy(out,ptr,words*4);
        b->readback->Unmap(0,&empty);
        return 0;
    }catch(...){return -1;}
}
// A separate symbol prevents older backends from interpreting Q6 records as Q4.
API int dx_run_q6(Backend* b,int key,const uint32_t* x,unsigned batch,unsigned rows,
                  unsigned blocks,unsigned reduce,void* result){
    return run_projection(b,key,nullptr,0,x,batch,rows,blocks,reduce,result,true);
}
