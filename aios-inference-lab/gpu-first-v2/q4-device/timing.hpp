// Device timestamps on the sole compute queue. Each command list has a
// leading marker, category endpoints, and a tail. No resolve in measured time.
ComPtr<ID3D12QueryHeap> timing;
Buf stampData;
UINT stampCount=0;
UINT64 frequency=0;
bool measure=false;
static constexpr unsigned maxStamps=262144,numCategories=43;
std::vector<unsigned char> kind;
void initTimers(){
    D3D12_QUERY_HEAP_DESC d={};
    d.Type=D3D12_QUERY_HEAP_TYPE_TIMESTAMP;d.Count=maxStamps;
    check(dev->CreateQueryHeap(&d,IID_PPV_ARGS(&timing)));
    check(q->GetTimestampFrequency(&frequency));
    require(frequency>0,"missing queue frequency");
    stampData=buffer(maxStamps*8,D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST);
    kind.resize(maxStamps);
}
void stamp(unsigned stage=255){
    if(!measure)return;
    require((stage<numCategories||stage==255)&&stampCount<maxStamps,"stage timestamp capacity");
    kind[stampCount]=(unsigned char)stage;
    list->EndQuery(timing.Get(),D3D12_QUERY_TYPE_TIMESTAMP,stampCount++);
}
void closeTimed(){stamp(42);check(list->Close());}
void dumpTimers(){
    measure=false;
    if(!stampCount)return;
    require(kind[0]==255&&kind[stampCount-1]==42&&stampCount>=2,"unpaired command timestamps");
    begin();
    list->ResolveQueryData(timing.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0,stampCount,stampData.Get(),0);
    check(list->Close());execute();
    D3D12_RANGE range={0,stampCount*8ull};void* raw=nullptr;
    check(stampData->Map(0,&range,&raw));
    auto times=(const UINT64*)raw;
    UINT64 ticks[numCategories]={},inside=0,gaps=0;
    unsigned counts[numCategories]={},lists=1;
    for(unsigned i=1;i<stampCount;i++){
        require(times[i]>=times[i-1],"non-monotonic device timeline");
        const UINT64 dt=times[i]-times[i-1];
        if(kind[i]==255){
            require(kind[i-1]==42,"overlapping list interval");++lists;gaps+=dt;
        }else{
            require(kind[i-1]!=42,"stage recorded outside a list");
            ticks[kind[i]]+=dt;++counts[kind[i]];inside+=dt;
        }
    }
    require(counts[42]==lists&&times[stampCount-1]-times[0]==inside+gaps,"device time reconciliation");
    D3D12_RANGE empty={};stampData->Unmap(0,&empty);
    printf("timerLists=%u timerCount=%u frequency=%llu insideMs=%.6f gapsMs=%.6f\n",
        lists,stampCount,frequency,1000.*inside/frequency,1000.*gaps/frequency);
    for(unsigned k=0;k<numCategories;k++)if(counts[k])
        printf("gpuStage=%u calls=%u ticks=%llu\n",k,counts[k],ticks[k]);
}
