// Stream methods for single-sequence live decoding. No trace file inputs.
const std::string liveDir="output/gpu-first-v2-live/";
static constexpr unsigned vocab=248320,header=8*2048+257,normal=header+1+8*10248;
Buf finalDown,finalUp,pleWeights,lm;
Bytes finalNorm,pleParams;
std::ifstream embedFile,shards[34];
struct Table{unsigned shard;uint64_t offset,rows;};
Table tables[128]{};
uint64_t factors[3],sizesLive[16],offsets[16];
std::vector<unsigned> history;

void loadMix(const std::string& stem,Buf& down,Buf& up,bool inject){
    Bytes data;
    append(data,stem+"input_mix_weight_down.weight",256*256*18);
    if(inject)append(data,stem+"block_inject_weight.weight",4*256*18);
    data.resize(288*256*18);
    down=weights(data,256);
    data.clear();
    append(data,stem+"input_mix_weight_up.weight",8192*8*18);
    up=weights(data,8);
}
void initLive(const std::string& root,const std::string& source){
    loadMix(root+"/hyper_connection_mixer.",finalDown,finalUp,false);
    Bytes data;
    append(data,root+"/layers.1.ple.key_proj.weight",8192*1152);
    append(data,root+"/layers.1.ple.value_proj.weight",2048*1152);
    pleWeights=weights(data,64);
    data.clear();
    append(data,root+"/lm_head.weight",vocab*1152);
    lm=weights(data,64);
    append(finalNorm,liveDir+"final",8192*4);
    append(pleParams,liveDir+"ple",57344*4);
    embedFile.open(root+"/embed_tokens.weight",std::ios::binary);
    std::ifstream meta(liveDir+"tables");
    for(auto& v:factors)meta>>v;
    for(auto& v:sizesLive){meta>>v;require(v!=0,"empty ngram table");}
    for(auto& v:offsets)meta>>v;
    for(auto& t:tables){
        meta>>t.shard>>t.offset>>t.rows;
        require(meta&&t.shard>0&&t.shard<=33,"ngram index");
        if(!shards[t.shard].is_open()){
            char name[80];sprintf_s(name,"/model-%05u-of-00033.safetensors",t.shard);
            shards[t.shard].open(source+name,std::ios::binary);
            require(shards[t.shard].good(),"missing ngram shard");
        }
    }
}
void lookup(char* dst){
    uint64_t ids[3]={248044,248044,248044};
    for(unsigned j=0;j<3&&j<history.size();j++){
        ids[j]=history[history.size()-1-j];
        if(j&&ids[j]==248044)break;
    }
    auto key=ids[0]*factors[0]^ids[1]*factors[1];
    for(unsigned h=0;h<16;h++){
        if(h==8)key^=ids[2]*factors[2];
        auto row=key%sizesLive[h]+offsets[h];
        bool found=false;
        for(auto t:tables){
            if(row>=t.rows){row-=t.rows;continue;}
            auto& f=shards[t.shard];f.seekg(t.offset+row*256);
            require(bool(f.read(dst+h*256,256)),"ngram read");
            found=true;break;
        }
        require(found,"ngram row out of bounds");
    }
}
unsigned tileMode=0,tileDowns=0,tilePacks=0,tileNorms=0;
unsigned fusion=0,mixLaunch=0,gateLaunch=0,downLaunch=0;
unsigned vocabMode=0,wordJobs=0,topJobs=0;
void dispatchLive(unsigned stage,unsigned groups,Buf& w){
    if(stage==15&&deltaMode){
        require(!predicting&&groups==32&&deltaMode==2,"delta plan");
        ++stageCounts[15];list->SetPipelineState(stages[94].Get());
    }else if((stage==28&&vocabMode)||(stage==29&&(vocabMode&2))){
        ++stageCounts[stage];
        unsigned first=predicting?74:69;
        unsigned selected=0;
        if(stage==28){
            require(groups==vocab/128&&vocabMode<=3,"word projection shape");
            if(vocabMode&1){groups=vocab/16;++wordJobs;}
            selected=first+vocabMode-1;
        }else{
            require(groups==1,"top shape");
            ++topJobs;selected=first+3+(vocabMode&1);
        }
        list->SetPipelineState(stages[selected].Get());
    }else if(predicting){
        ++stageCounts[stage];
        unsigned shader=0;
        switch(stage){
            case 7: ++tileNorms;shader=58;break;
            case 8: shader=59;break;
            case 34: shader=60;break;
            case 10: groups=128;++mixLaunch;shader=61;break;
            case 11: shader=62;break;
            case 28: shader=63;break;
            case 29: shader=64;break;
            default: throw std::runtime_error("unknown prediction stage");
        }
        list->SetPipelineState(stages[shader].Get());
    }else if(pairedProjections&&(stage==12||stage==35||stage==33)){
        ++stageCounts[stage];
        if(stage==33){
            require(groups==128,"projection output dimensions");
            ++dualOut;list->SetPipelineState(stages[56].Get());
        }else{
            require(groups==772||groups==576,"projection input dimensions");
            ++dualIn;list->SetPipelineState(stages[55].Get());
        }
    }else if(stage==46){
        ++stageCounts[34];++tileDowns;list->SetPipelineState(stages[46].Get());
    }else if(stage==47){
        ++tilePacks;list->SetPipelineState(stages[laneStage(47)].Get());
    }else if((tileMode&2)&&(stage==7||stage==27)){
        ++stageCounts[stage];++tileNorms;list->SetPipelineState(stages[stage==7?48:49].Get());
    }else if(stage==10&&(fusion&1)){
        ++stageCounts[10];++mixLaunch;groups=128;
        list->SetPipelineState(stages[42].Get());
    }else list->SetPipelineState(pso(stage));
    list->SetComputeRootShaderResourceView(0,w->GetGPUVirtualAddress());
    if(phaseWidth){dispatchPhase(groups);if(stage!=46)stamp(stage==47?34:stage);return;}
    list->Dispatch(groups,1,1);
    D3D12_RESOURCE_BARRIER b={};b.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;b.UAV.pResource=work.Get();
    list->ResourceBarrier(1,&b);if(stage!=46)stamp(stage==47?34:stage);
}
unsigned config=0,outputCalls=0,routerCalls=0;
bool four=false; unsigned alternateCalls=0; bool fourInput=false;unsigned inputRows=0;bool wide=false; unsigned wideCalls=0,baseCalls=0;
void mixLive(Buf& down,Buf& up,bool mlp){
    dispatchLive(mlp?27:7,4,down);dispatchLive(8,64,down);
    if(wide){wideCalls++;if(four){++alternateCalls;if((tileMode&1)&&down.Get()!=finalDown.Get()){dispatchLive(46,132,down);dispatchLive(47,2,down);}else dispatchLive(34,9,down);}else dispatchLive(31,9,down);}else{baseCalls++;dispatchLive(9,3,down);}dispatchLive(10,16,up);
}
void liveGraph(Layer& l){
    list->SetComputeRootShaderResourceView(3,missG->GetGPUVirtualAddress());
    if(l.index==0)dispatchLive(17,64,l.mixDown);
    if(l.index==1){
        unsigned groups[]={16,80,8,4,4,64};
        for(unsigned k=0;k<6;k++)dispatchLive(18+k,groups[k],pleWeights);
    }
    mixLive(l.mixDown,l.mixUp,false);
    dispatchLive(11,16,l.inputProj);
    if(fourInput){
        require(l.projRows==(l.index%4==3?9216u:12352u),"attention rows");
        inputRows+=phaseWidth?phaseWidth:1;
        dispatchLive(35,l.projRows/16,l.inputProj);
    }else dispatchLive(12,pairedProjections?l.projRows/16:(l.projRows+127)/128,l.inputProj);
    if(l.index%4==3){
        dispatchLive(24,18,l.inputProj);dispatchLive(25,16,l.inputProj);
    }else{
        dispatchLive(14,64,l.inputProj);dispatchLive(15,32,l.inputProj);
    }
    dispatchLive(16,32,l.outputProj);if(config&1){outputCalls+=phaseWidth?phaseWidth:1;dispatchLive(33,128,l.outputProj);}else dispatchLive(13,16,l.outputProj);
    dispatchLive(26,64,l.outputProj);
    mixLive(l.mlpDown,l.mlpUp,true);
}
unsigned predict(){
    auto x=(char*)mapped(in);
    memcpy(x+4*normal,finalNorm.data(),finalNorm.size());
    in->Unmap(0,nullptr);
    begin();list->SetComputeRootSignature(root.Get());
    list->SetComputeRootShaderResourceView(6,in->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(1,in->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(2,work->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(3,missG->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(4,rounding->GetGPUVirtualAddress());
    mixLive(finalDown,finalUp,false);
    dispatchLive(11,16,lm);dispatchLive(28,vocab/128,lm);
    dispatchLive(29,1,lm);
    transition(work,uav,srcState);
    list->CopyBufferRegion(result.Get(),0,work.Get(),0,4);
    transition(work,srcState,uav);closeTimed();execute();
    unsigned best=*(const unsigned*)mapped(result,4);
    require(best<vocab,"invalid vocabulary score");
    D3D12_RANGE none={};result->Unmap(0,&none);
    return best;
}
