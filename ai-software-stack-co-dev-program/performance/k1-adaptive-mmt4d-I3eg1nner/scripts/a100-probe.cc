#include <spert.hpp>
#include <cstdio>
#include <cstring>
#include <sched.h>
static unsigned long vl(){unsigned long n;asm volatile("csrr %0, vlenb":"=r"(n));return n;}
int main(){
    setbuf(stdout,nullptr);
    printf("host cpu=%d vlenb=%lu\n",sched_getcpu(),vl());
    auto h=spert::backend("spacemit-k3");
    if(!h.valid())return 1;
    auto i=spert::backend_info(h);
    printf("name=%s arch=%lx cores=%zu shared=%zu vlen=%zu\n",spert::backend_name(h),(unsigned long)i.core_arch_id,i.num_cores,i.shared_mem_size,i.vlen);
    if(strcmp(spert::backend_name(h),"spacemit-k3")||i.core_arch_id!=0xa064)return 2;
    spert::Stream s(h,1);
    if(!s.valid())return 3;
    unsigned long v[4]={};
    auto f=s.launch(spert::Grid{4},[&](spert::Context* c){v[c->program_id()]=vl();});
    if(!f.valid()||f.sync()!=spert::Status::Ok)return 4;
    printf("granted=%u tile_vlenb=%lu,%lu,%lu,%lu\n",s.core_count(),v[0],v[1],v[2],v[3]);
    for(auto n:v)if(n!=128)return 5;
    return 0;
}
