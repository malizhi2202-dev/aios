#include <iostream>
struct Request {
    Stream::Lane lane;
    unsigned limit;
    std::vector<unsigned> prompt,out;
    bool done()const{return out.size()>=limit||out.back()==248046||out.back()==248044;}
};
void checkWave32(Device& gpu){
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 opts={};
    check(gpu.dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1,&opts,sizeof(opts)));
    printf("waveOps=%u waveMin=%u waveMax=%u\n",opts.WaveOps,opts.WaveLaneCountMin,opts.WaveLaneCountMax);
    require(opts.WaveOps&&opts.WaveLaneCountMin==32&&opts.WaveLaneCountMax==32,"requires hardware 32-lane waves");
}
int main(int argc,char** argv)try{
    require(argc==11,"live weights routes source hot hostSlots lanes share workers protect");
    unsigned width=std::stoul(argv[6]),share=std::stoul(argv[7]);
    require(width>0&&width<=16&&!share,"invalid width/share");
    require(std::stoul(argv[8])==3,"unsupported command protocol");
    const unsigned legacySlots=std::stoul(argv[5]);
    require(legacySlots==64 || (legacySlots==96 && width==8),"unexpected launch profile");
    const std::string schedule=argv[10];
    require(!schedule.empty()&&schedule.size()<=192&&schedule.find_first_not_of("0123")==std::string::npos,"configuration");
    auto loadStart=Clock::now();
    Stream s(argv[1],argv[2],argv[3],std::stoul(argv[4]),width,40);
    auto cpu=[](){
        FILETIME a,b,k,u;
        require(GetProcessTimes(GetCurrentProcess(),&a,&b,&k,&u)!=0,"process times");
        auto ticks=[](FILETIME f){return (uint64_t(f.dwHighDateTime)<<32)+f.dwLowDateTime;};
        return (ticks(k)+ticks(u))/10000.;
    };
    std::vector<Request> r(width);
    for(unsigned i=0;i<width;i++){
        unsigned id,n,test;
        auto& q=r[i];
        require(bool(std::cin>>id>>q.limit>>test>>n)&&id==i&&!test&&n&&n<=128&&q.limit&&q.limit<=129-n,"request limits");
        q.prompt.resize(n);
        for(auto& a:q.prompt)require(bool(std::cin>>a)&&a<Stream::vocab,"invalid token");
        if(i==0)s.swapLane(q.lane);
        else{
            q.lane.w=s.buffer((8*stride+extraWork)*4,D3D12_HEAP_TYPE_DEFAULT,uav);
            q.lane.x=s.buffer(8*8192+(257+extraInput)*4,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
        }
    }

    ComPtr<IDXGIFactory4> dx;ComPtr<IDXGIAdapter3> adapter;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&dx)));
    check(dx->EnumAdapterByLuid(s.dev->GetAdapterLuid(),IID_PPV_ARGS(&adapter)));
    DXGI_QUERY_VIDEO_MEMORY_INFO mem{};
    check(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&mem));
    printf("allocated=%llu available=%llu\n",mem.CurrentUsage,mem.Budget);
    require(mem.CurrentUsage+(384ull<<20)<=mem.Budget,"residency margin");
    printf("constantBytes=%llu\n",s.constantBytes);
    checkWave32(s);s.initTimers();
    if(schedule.find_first_not_of("0")!=std::string::npos)s.initHelpers();
    printf("grouped=%u bootMs=%.3f fixedMs=%.3f fixedReads=%llu coldReads=%llu\n",1u,elapsed(loadStart),s.groupedFixedMs,s.fixedReads,s.coldReads);
    printf("int16_group=32 stages=107 original_stages=38\n");
    for(unsigned trial=0;trial<schedule.size();trial++){
    const unsigned modeId=0,policy=unsigned(schedule[trial]-48);
    s.pairedProjections=true;s.groupedOutput=true;const bool front=true;
    s.assistMode=policy?3u:0u;s.activeFloor=policy==1?4:policy?4-policy:17;
    if(s.split(width))require(bool(s.helpers),"helper pool unavailable");
    s.pipeMode=front?(width==16?2u:1u):0u;s.vocabMode=front?3:0;
    s.expertSwitch=front?3:0;
    s.deltaMode=front?2:0;
    s.laneMode=front?3:0;s.wordJobs=s.topJobs=0;
    s.headGroups=s.headItems=s.dualIn=s.dualOut=s.dualRouter=0;
    s.sideLists=s.sideJobs=s.sideLayers=s.sideMatches=s.sideReads=s.sideChecks=s.sideBusy=s.sideMax=0;
    s.sideCompute=s.sideWait=0;
    s.inspectGraph=true;s.depth=40;s.reuseLists=true;
    s.tileMode=front&&width<=2?3:2;s.pairMode=3;
    s.deferDown=true;
    for(auto& memo:s.memo)memo.width=0;
    s.recordings=s.reissues=0;s.packedUp=s.packedDown=0;s.tileDowns=s.tilePacks=s.tileNorms=0;
    s.groupLimit=16;s.trackRank=true;
    s.uploaded=s.savedInput=0;
    for(auto& row:s.initializedRows)for(auto& cell:row)cell=nullptr;
    s.fusion=7;s.selectMode=1;s.selectCount=0;s.mixLaunch=s.gateLaunch=s.downLaunch=0;
    s.routeDigest=14695981039346656037ull;
    std::fill_n(s.stageCounts,38,0u);
    const unsigned stateWords=8*stride+extraWork;
    if(trial)for(unsigned i=0;i<width;i++){
        unsigned id,test,n;auto& q=r[i];
        require(bool(std::cin>>id>>q.limit>>test>>n)&&id==i&&!test&&n&&n<=128&&q.limit&&q.limit<=129-n,"next request");
        q.prompt.resize(n);
        for(auto& a:q.prompt)require(bool(std::cin>>a)&&a<Stream::vocab,"invalid next input");
    }
    const unsigned protect=std::stoul(argv[9]);
    require(protect==unsigned(width>=8)&&s.phases,"launch profile");
    s.wide=true;s.config=3;s.four=true;
    s.fourInput=width==1;
    s.inputRows=s.wideCalls=s.baseCalls=s.routerCalls=s.outputCalls=s.alternateCalls=0;
    s.gateRows=s.downRows=s.allExperts=0;s.variantQ4=3;
    s.stampCount=0;s.coldRequests=0;
    auto init=Clock::now();
    s.minFree=~0ull;s.reservePhysical();
    double setup=elapsed(init);
    check(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&mem));
    printf("after_reset=%llu reset_budget=%llu\n",mem.CurrentUsage,mem.Budget);fflush(stdout);
    require(mem.CurrentUsage+(384ull<<20)<=mem.Budget,"local budget after reset");
    std::vector<double> ready[16];
    for(unsigned j=0;j<width;j++){
        auto& q=r[j];
        q.out.clear();q.lane.ids.clear();q.lane.route=14695981039346656037ull;q.lane.visits=0;
        q.out.reserve(q.limit);q.lane.ids.reserve(q.prompt.size()+q.limit);
        ready[j].reserve(q.limit);
    }
    printf("trial=%u protect=%u variant=%u fast=%u\n",trial,protect,1u,0u);fflush(stdout);
    auto start=Clock::now();
    std::vector<Stream::Lane*> a;
    unsigned shared=0;
    auto predict=[&](Request& q){
        s.swapLane(q.lane);q.out.push_back(s.predict());ready[&q-r.data()].push_back(elapsed(start));s.swapLane(q.lane);
    };
    auto predictAll=[&](bool initial){
        unsigned pending[16],tokens[16],n=0;
        Stream::Lane* lanes[16];
        for(unsigned j=0;j<width;++j)if(initial||!r[j].done()){
            lanes[n]=&r[j].lane;pending[n++]=j;
        }
        if(n<=1||!s.groupedOutput){
            for(unsigned j=0;j<n;++j)predict(r[pending[j]]);
            return;
        }
        s.predictGroup(lanes,n,tokens);
        const double at=elapsed(start);
        for(unsigned j=0;j<n;++j){
            r[pending[j]].out.push_back(tokens[j]);ready[pending[j]].push_back(at);
        }
    };
    for(;;){
        a.clear();
        for(auto& q:r)if(q.lane.ids.size()<q.prompt.size()){
            q.lane.ids.push_back(q.prompt[q.lane.ids.size()]);a.push_back(&q.lane);
        }
        if(a.empty())break;
        s.residentAdvance(a);
    }
    predictAll(true);
    double first=elapsed(start);
    printf("policy=%u\n",policy);
    printf("precision=%u laneBytes=%u\n",modeId,stateWords*4);
    // All expert weights are initialized. The decoder has no file
    // access path for expert misses. PLE and embedding lookup stay live.
    const uint64_t beforeDecode=Read::issued;
    require(beforeDecode==2ull*(s.fixedReads+s.coldReads),"expert traffic during prefill");
    s.headGroups=s.headItems=0;
    s.fills=s.served=s.bypassed=s.planCalls=0;
    s.submissions=s.graphSteps=s.graphLists=s.graphBatches=0;
    s.earlyCalls=s.lateCalls=0;    s.measure=false;s.downFills=s.wideGroups=0;
    const auto preAssist=s.sideJobs,preMatched=s.sideMatches,preWords=s.sideChecks;
    s.sideLists=s.sideJobs=s.sideLayers=s.sideMatches=s.sideReads=s.sideChecks=s.sideBusy=s.sideMax=0;
    s.sideCompute=s.sideWait=0;
    const unsigned promptLists=s.recordings,promptReuse=s.reissues;s.recordings=s.reissues=0;
    double cpuStart=cpu();
    auto t=Clock::now();
    unsigned steps=0;
    auto requests=s.coldRequests;
    for(;;){
        a.clear();
        for(auto& q:r)if(!q.done()){
            q.lane.ids.push_back(q.out.back());a.push_back(&q.lane);steps++;
        }
        if(a.empty())break;
        s.residentAdvance(a);
        predictAll(false);
    }
    double ms=elapsed(t);
    printf("native=1 ioDepth=%u host_slots=%u legacySlots=%u helpers=%u\n",s.ioDepth,s.coldSize,legacySlots,s.split(width)?unsigned(s.helpers->workers.size()):0u);
    printf("pipeMode=%u earlyCalls=%llu lateCalls=%llu\n",s.pipeMode,s.earlyCalls,s.lateCalls);
    printf("vocabMode=%u wordJobs=%u topJobs=%u\n",s.vocabMode,s.wordJobs,s.topJobs);
    printf("expertSwitch=%u deltaMode=%u laneMode=%u tileMode=%u\n",s.expertSwitch,s.deltaMode,s.laneMode,s.tileMode);
    printf("assist=%u assistLists=%llu sideLayers=%llu sideReads=%llu sideJobs=%llu sideMax=%u sideBusy=%llu sideWait=%.3f sideCompute=%.3f\n",s.assistMode,s.sideLists,s.sideLayers,s.sideReads,s.sideJobs,s.sideMax,s.sideBusy,s.sideWait,s.sideCompute);
    printf("preAssist=%llu preMatch=%llu preWords=%llu sideMatch=%llu sideWords=%llu\n",preAssist,preMatched,preWords,s.sideMatches,s.sideChecks);
    printf("activeFloor=%u\n",s.activeFloor);
    printf("paired=%u inputDual=%u outputDual=%u routerPair=%u\n",unsigned(s.pairedProjections),s.dualIn,s.dualOut,s.dualRouter);
    printf("groupedHead=%u headGroups=%u headItems=%u\n",unsigned(s.groupedOutput),s.headGroups,s.headItems);
    printf("phases=%u\n",unsigned(s.phases));
    printf("decode_cpu_ms=%.3f\n",cpu()-cpuStart);
    DXGI_QUERY_VIDEO_MEMORY_INFO local{},host{};
    check(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,&host));
    check(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&local));
    printf("local_budget=%llu local_after=%llu host_budget=%llu nonlocal_after=%llu\n",local.Budget,local.CurrentUsage,host.Budget,host.CurrentUsage);fflush(stdout);
    require(local.CurrentUsage+(384ull<<20)<=local.Budget,"local budget after generation");
    require(host.CurrentUsage+(512ull<<20)<=host.Budget,"host budget at end");
    printf("pairedGate=%u pairedDown=%u\n",s.packedUp,s.packedDown);
    printf("tileDowns=%u tilePacks=%u tileNorms=%u\n",s.tileDowns,s.tilePacks,s.tileNorms);
    printf("downFills=%llu deferDown=%u\n",s.downFills,unsigned(s.deferDown));
    printf("resubmit=%u recorded=%u reissued=%u promptLists=%u promptReuse=%u\n",unsigned(s.reuseLists),s.recordings,s.reissues,promptLists,promptReuse);
    printf("sparse=%u retainedBytes=%llu writtenBytes=%llu\n",unsigned(s.compactMode!=0),s.savedInput,s.uploaded);
    printf("selectCount=%u mixLaunch=%u gateLaunch=%u downLaunch=%u\n",s.selectCount,s.mixLaunch,s.gateLaunch,s.downLaunch);
    printf("groupLimit=%u wideGroups=%llu rankCalls=%llu serial=%016llx\n",
        s.groupLimit,s.wideGroups,s.trackRank?s.planCalls:0ull,s.routeDigest);
    s.routeDigest=14695981039346656037ull;
    for(unsigned j=0;j<width;j++){
        auto& lane=r[j].lane;
        require(lane.visits==320ull*(r[j].prompt.size()+r[j].out.size()-1),"missing lane routes");
        printf("request=%u routeHash=%016llx visits=%llu\n",j,lane.route,lane.visits);
        s.routeDigest=(s.routeDigest^lane.route)*1099511628211ull;
    }
    printf("cacheFills=%llu cacheHits=%llu cacheBypass=%llu cacheDispatch=%llu\n",s.fills,s.served,s.bypassed,s.planCalls);
    printf("resGraph=%u layersPerList=%u audited=%u digest=%016llx\n",unsigned(s.resident),s.depth,unsigned(s.inspectGraph),s.routeDigest);
    printf("dispatchLists=%llu graphSteps=%llu graphLists=%llu graphBatches=%llu free_min=%llu\n",s.submissions,s.graphSteps,s.graphLists,s.graphBatches,s.minFree);
    require(Read::issued==beforeDecode,"unexpected expert I/O");
    printf("expert_mapping=1 slotTransfers=0 hits=0 reads=%llu copies=0 expertPlaneReads=%llu setup_ms=%.3f\n",
           Read::issued-beforeDecode,beforeDecode,setup);
    PROCESS_MEMORY_COUNTERS pm={};GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof(pm));
    printf("width=%u shared=%u first_ms=%.3f decode_ms=%.3f steps=%u tps=%.4f requests=%zu peak_MiB=%.2f\n",
        width,shared,first,ms,steps,ms?1000.*steps/ms:0,s.coldRequests-requests,pm.PeakWorkingSetSize/1048576.);
    for(unsigned j=0;j<width;j++){
        printf("done=%u tokens=[",j);
        for(unsigned k=0;k<r[j].out.size();k++)printf("%s%u",k?",":"",r[j].out[k]);
        printf("]\n");
    }
    printf("dispatch=");for(unsigned i=0;i<38;i++)printf("%s%u",i?",":"",s.stageCounts[i]);printf("\n");
    printf("gateRows=%u downRows=%u allExperts=%u\n",s.gateRows,s.downRows,s.allExperts);
    printf("q4_output=%u q4_router=%u parallel_input=%u\n",s.outputCalls,s.routerCalls,s.inputRows);
    printf("alternate=%u\n",s.alternateCalls);
    printf("wide=1\nwide_calls=%u base_calls=%u\n",s.wideCalls,s.baseCalls);
    for(unsigned j=0;j<width;j++){
        printf("lane=%u ready_ms=[",j);
        for(unsigned k=0;k<ready[j].size();k++)printf("%s%.6f",k?",":"",ready[j][k]);
        printf("]\n");
    }
    printf("clocked=%u\n",unsigned(s.measure));s.dumpTimers();
    fflush(stdout);
    }
    return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
