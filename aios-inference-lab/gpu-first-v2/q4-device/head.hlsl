// Each group belongs to one request. Neighbouring x groups consume
// the same weight rows. Keep the original reduction order within each row.
// Only the word-packing and output jobs use this descriptor table.
uint3 outputGroup(uint3 g) { return uint3(g.y,0,0); }
uint3 outputThread(uint3 g,uint lane) { return uint3(g.y*128+lane,0,0); }

[numthreads(128,1,1)]
void batchNorm(uint3 g:SV_GroupID,uint lane:SV_GroupIndex) {
    sequenceId=g.x;
    tileStreams(outputGroup(g),lane);
}
[numthreads(128,1,1)]
void batchPack(uint3 g:SV_GroupID,uint lane:SV_GroupIndex) {
    sequenceId=g.x;
    packStreams(outputThread(g,lane),lane);
}
[numthreads(512,1,1)]
void batchMix(uint3 g:SV_GroupID,uint lane:SV_GroupIndex) {
    sequenceId=g.x;
    mixFour(lane,outputGroup(g));
}
[numthreads(256,1,1)]
void batchUp(uint3 g:SV_GroupID,uint lane:SV_GroupIndex) {
    sequenceId=g.x;
    mixStreams4(outputGroup(g),lane);
}
[numthreads(128,1,1)]
void batchProjection(uint3 g:SV_GroupID,uint lane:SV_GroupIndex) {
    sequenceId=g.x;
    packAttention(outputThread(g,lane),lane,outputGroup(g));
}
[numthreads(128,1,1)]
void batchHead(uint3 g:SV_GroupID,uint lane:SV_GroupIndex) {
    sequenceId=g.x;
    headLive(outputThread(g,lane));
}
[numthreads(256,1,1)]
void batchArgmax(uint3 g:SV_GroupID,uint lane:SV_GroupIndex) {
    sequenceId=g.x;
    greedyLive(lane);
}
