// Only misses that occur once can lose to a resident page. Repeated keys
// come first; all remaining scores decrease as the victim cost increases.
// The first rejection is therefore an upper bound on the compact fill list.
groupshared uint accepted;


[numthreads(128,1,1)]
void cacheAdmit(uint lane:SV_GroupIndex){
    const uint count=8*asuint(Z[12016]),maxPages=asuint(Z[12017]);
    const bool reset=asuint(Z[12018])!=0;
    [unroll]for(uint i=0;i<2;i++){
        uint pos=i*128+lane;
        uint value=0;
        if(!reset)value=ExpertPool.Load(2048+4*pos);
        recent[pos]=(value*235u)>>8;
    }
    uint entry=0;
    if(lane<maxPages&&!reset)entry=ExpertPool.Load(4*lane);
    priorId[lane]=(entry&511u)-1u;
    if(lane==0){replaceable=0;accepted=128;}
    const uint b=scratchBase16(lane>>3);
    uint keyId=INVALID_KEY;
    if(lane<count)keyId=A[b+IDS+(lane&7)];
    wanted[lane]=keyId;
    GroupMemoryBarrierWithGroupSync();
    uint hitPage=INVALID_KEY,first=lane,copies=0;
    bool pin=false;
    [loop]for(uint j=0;j<count;j++){
        if(wanted[j]==priorId[lane])pin=true;
        if(wanted[j]==keyId){++copies;first=min(first,j);}
    }
    [loop]for(uint p=0;p<maxPages;p++)if(priorId[p]==keyId)hitPage=p;
    uint src=0;
    if(lane<count)src=asuint(X[8*2048+keyId]);
    bool absent=lane<count&&src>=65536&&hitPage==INVALID_KEY;
    firstRequest[lane]=first;
    needs[lane]=(absent&&first==lane)?1u:0u;
    sourceCode[lane]=src;
    pinned[lane]=pin?1u:0u;
    multiplicity[lane]=copies;
    // Every request for the same expert has one canonical lane.
    if(lane<count&&first==lane&&src>=65536)recent[keyId]+=4096;
    GroupMemoryBarrierWithGroupSync();
    [unroll]for(uint chunk=0;chunk<2;chunk++){
        uint pos=128*chunk+lane;
        ExpertPool.Store(2048+4*pos,recent[pos]);
    }
    heat[lane]=priorId[lane]==INVALID_KEY?0:recent[priorId[lane]&255];
    GroupMemoryBarrierWithGroupSync();
    if(lane<maxPages){
        ExpertPool.Store(4*lane,(heat[lane]<<9)|(priorId[lane]+1u));
        if(!pin){
            uint ordinal=0;
            [loop]for(uint q=0;q<maxPages;q++){
                if(!pinned[q]&&(heat[q]<heat[lane]||(heat[q]==heat[lane]&&q<lane)))++ordinal;
            }
            victim[ordinal]=lane;InterlockedAdd(replaceable,1u);
        }
    }
    AllMemoryBarrierWithGroupSync();
    uint fills=0,place=0,hits=0;
    [loop]for(uint t=0;t<count;t++){
        if(needs[t]!=0){
            ++fills;
            uint other=wanted[t];
            bool higher=multiplicity[t]>copies;
            if(multiplicity[t]==copies){
                uint a=recent[other&255],z=recent[keyId&255];
                higher=a>z||(a==z&&other<keyId);
            }
            place+=uint(higher);
        }
        if(firstRequest[t]==t&&sourceCode[t]>=65536&&!needs[t])++hits;
    }
    if(absent&&first==lane&&place<replaceable&&copies==1){
        const uint threshold=asuint(Z[12021])>=3?7500:0;
        if(recent[keyId]<max(threshold,heat[victim[place]]))InterlockedMin(accepted,place);
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane==0){
        const uint copied=min(fills,min(replaceable,accepted));
        ExpertPool.Store(512,copied);
        A[RESOLVED+16]=copied;A[RESOLVED+17]=hits;
        A[RESOLVED+18]=fills-copied;A[RESOLVED+19]=replaceable;
    }
    if(lane<count){
        uint location=src;
        if(hitPage!=INVALID_KEY)location=SLOT_BASE+hitPage;
        else if(absent&&place<replaceable&&place<accepted){
            uint page=victim[place];
            location=SLOT_BASE+page;
            if(first==lane){
                ExpertPool.Store(4*page,(recent[keyId]<<9)|(keyId+1u));
                ExpertPool.Store2(1024+8*place,uint2(src-65536,page));
            }
        }
        A[b+RESOLVED+8+(lane&7)]=uint(absent);
        A[b+RESOLVED+(lane&7)]=location;
    }
}
