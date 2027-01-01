#include <spert.hpp>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <riscv_vector.h>
int main(){
    auto h=spert::backend("spacemit-k3");
    assert(h.valid() && spert::backend_info(h).core_arch_id==0xa064);
    spert::Stream stream(h,1);
    assert(stream.valid() && stream.core_count()==1);
    for(int n:{8192,65536,131072}){
        auto src=(unsigned char*)spert::Alloc(n,spert::kMemMMZ);assert(src);
        for(int i=0;i<n;i++)src[i]=(i*13+7)%251;
        for(int mode=0;mode<3;mode++){
            printf("copy %d %d",n,mode);
            for(int r=0;r<10;r++){
                int good=0;long elapsed=0;
                auto f=stream.launch(spert::Grid{1},[&](spert::Context* c){
                    assert(__riscv_vlenb()==128);
                    auto b=c->alloc_shared(2*n);assert(b.data && b.size>=2u*n);
                    auto dst=(unsigned char*)b.data;
                    memcpy(dst+n,src,n);memset(dst,0,n);
                    auto start=std::chrono::steady_clock::now();
                    for(int t=0;t<32;t++){
                        if(mode==2){auto a=c->copy_async(dst,src,n);assert(a.valid() && a.sync()==spert::Status::Ok);}
                        else memcpy(dst,mode?dst+n:src,n);
                        asm volatile("":::"memory");
                    }
                    elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
                    good=memcmp(dst,src,n)==0;c->free_shared(b);
                });
                assert(f.valid() && f.sync()==spert::Status::Ok && good && elapsed>0);
                if(r)printf(" %ld",elapsed);
            }
            puts("");
        }
        spert::Free(src);
    }
    puts("complete");
}
