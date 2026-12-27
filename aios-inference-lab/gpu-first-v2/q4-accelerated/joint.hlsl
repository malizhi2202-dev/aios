// Host-assisted misses never enter the local projections. Only ready
// resident experts participate in the previous overlapping gate dispatch.
[numthreads(32,1,1)]
void nextLocal(uint3 g:SV_GroupID){
    if(!readyGate(g)&&!helped(g.y,g.z))preselected(g,false,true);
}
[numthreads(32,1,1)]
void finalLocal(uint3 g:SV_GroupID){
    if(!helped(g.y,g.z))preselected(g,true,true);
}
[numthreads(128,1,1)]
void middleLocal(uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex){
    if(helped(id.y,id.z))return;
    uint b=scratchBase16(id.y),u=b+UP+id.z*1024+id.x;
    precise float x=asfloat(A[u]);
    precise float v=(x*sigmoid(x))*asfloat(A[u+512]);
    waveQuant(v,id.x,lane,b+MID+id.z*272,512);
}
