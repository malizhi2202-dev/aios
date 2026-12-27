#pragma once
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <memory>
namespace side {
struct Work {
    const unsigned char *gate,*down;
    const Input<64>* x;
    float* y;
    unsigned lane,expert;
};
struct Pool{
    Rounding table;
    Work jobs[128]{};
    std::atomic<unsigned> cursor{0};
    std::vector<std::thread> workers;
    std::mutex lock;
    std::condition_variable ready,done;
    unsigned generation=0,remaining=0,count=0;
    bool stop=false;
    void batch(){
        for(;;){
            unsigned i=cursor.fetch_add(1,std::memory_order_relaxed);
            if(i>=count)return;
            const auto& w=jobs[i];
            expert(table,w.gate,w.down,*w.x,w.y);
        }
    }
    void loop(){
        unsigned last=0;
        for(;;){
            std::unique_lock<std::mutex> guard(lock);
            ready.wait(guard,[&](){return stop||generation!=last;});
            if(stop)return;
            last=generation;
            guard.unlock();
            batch();
            guard.lock();
            if(--remaining==0)done.notify_one();
        }
    }
    void launch(unsigned n){
        require(workers.empty()&&n>0&&n<=15&&supported(),"AVX-512 native helper unavailable");
        for(unsigned j=0;j<n;++j)workers.emplace_back([this](){loop();});
    }
    void run(unsigned total){
        if(!total)return;
        require(total<=128&&!workers.empty(),"helper dimensions");
        count=total;cursor.store(0,std::memory_order_relaxed);
        if(total==1){batch();return;}
        std::unique_lock<std::mutex> guard(lock);
        ++generation;
        remaining=unsigned(workers.size());
        guard.unlock();
        ready.notify_all();
        batch();
        guard.lock();
        done.wait(guard,[&](){return remaining==0;});
    }
    ~Pool(){
        {std::lock_guard<std::mutex> guard(lock);stop=true;}
        ready.notify_all();
        for(auto& w:workers)w.join();
    }
};
} // namespace side
