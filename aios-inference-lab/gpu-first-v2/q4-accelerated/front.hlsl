// Dedicated hot, pooled and mapped sources on both sides of the overlap.
[numthreads(32,1,1)]
void quickWarm(uint3 g:SV_GroupID){
    if(readyGate(g))preselected(g,false,true);
}
[numthreads(32,1,1)]
void quickCold(uint3 g:SV_GroupID){
    if(!readyGate(g))preselected(g,false,true);
}
[numthreads(128,1,1)]
void quickTogether(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){
    uint copies=ExpertPool.Load(512)*24;
    uint total=copies+144u*asuint(Z[12016]);
    if(g.x>=total)return;
    uint before=g.x*copies/total;
    uint after=(g.x+1)*copies/total;
    [branch]if(before<after){
        populatePlane(uint3((before%24)*128+lane,before/24,0),24,0,GATE_BYTES);
    }else{
        uint index=g.x-before;
        uint3 job=uint3(4*(index%16)+lane/32,index/144,(index/16)%9);
        if(readyGate(job))preselected(job,false,true);
    }
}
