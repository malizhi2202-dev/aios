// Cached and shared experts can consume their gate plane while other
// physical pages are being populated. Cold and bypassed experts wait.
bool readyGate(uint3 group){
    if(group.z==8)return true;
    return A[scratchBase16(group.y)+RESOLVED+8+group.z]==0;
}
[numthreads(32,1,1)]
void warmGate(uint3 group:SV_GroupID){
    if(readyGate(group))pairRows(group,false);
}
[numthreads(32,1,1)]
void coldGate(uint3 group:SV_GroupID){
    if(!readyGate(group))pairRows(group,false);
}
// Four 32-thread waves cover 4 row tiles or a single 128-thread copy.
// c(i+1)-c(i) assigns evenly spaced copy groups in [0, copies+tiles).
void together(uint group,uint lane,uint span){
    uint copies=ExpertPool.Load(512)*span;
    uint total=copies+144u*asuint(Z[12016]);
    if(group>=total)return;
    uint before=(group*copies)/total;
    uint after=((group+1)*copies)/total;
    [branch]if(before<after){
        populatePlane(uint3((before%span)*128+lane,before/span,0),span,0,GATE_BYTES);
    }else{
        uint index=group-before;
        uint3 job=uint3(4*(index%16)+lane/32,index/144,(index/16)%9);
        if(readyGate(job))pairRows(job,false);
    }
}
[numthreads(128,1,1)]
void overlap24(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){together(g.x,lane,24);}
[numthreads(128,1,1)]
void overlap8(uint3 g:SV_GroupID,uint lane:SV_GroupIndex){together(g.x,lane,8);}
