// Each lane owns its recurrent state, KV, history and input upload.
struct Lane {Buf w,x;std::vector<unsigned> ids;uint64_t route=0,visits=0;};
static constexpr unsigned secondBase=19000000,bankWords=8*(stride+8192+2052);
static_assert(2000000+30*(524288+5*8192)<=secondBase,"bank overlaps recurrent states");
static_assert(secondBase+bankWords<=20000000&&20000000+11*8192<=8*stride+extraWork,"bank overlaps history");
unsigned groupLimit=8;uint64_t wideGroups=0;
static unsigned laneAt(unsigned j,unsigned off,unsigned pitch){
    require(j<16&&off+8*pitch<=bankWords,"lane address out of range");
    return (j>=8?secondBase:0u)+off+(j%8)*pitch;
}
Lane* active[16]={};
unsigned routeLane=0;
size_t coldRequests=0;
void swapLane(Lane& a){
    work.Swap(a.w);in.Swap(a.x);history.swap(a.ids);
}
void gather(){
    if(routeLane){
        auto& dst=active[0]->w;
        transition(dst,uav,dest);
        auto take=[&](unsigned off,unsigned len){
            list->CopyBufferRegion(dst.Get(),4*laneAt(routeLane,off,len),work.Get(),4*off,4*len);
        };
        list->CopyBufferRegion(dst.Get(),4*laneAt(routeLane,0,stride),work.Get(),0,1408*4);
        take(8*stride,8192);
        take(8*(stride+8192),2052);
        transition(dst,dest,uav);
    }
}
void scatter(unsigned n){
    if(n<=1)return;
    transition(work,uav,srcState);
    for(unsigned j=1;j<n;j++){
        auto& dst=active[j]->w;
        transition(dst,uav,dest);
        list->CopyBufferRegion(dst.Get(),4*8*stride,work.Get(),4*laneAt(j,8*stride,8192),32768);
        transition(dst,dest,uav);
    }
    transition(work,srcState,uav);
}
