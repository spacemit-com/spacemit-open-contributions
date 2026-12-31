"""Check raw vs sliced launches. No timing reported for failed grids."""
import csv
import os
import sys
import k3sm_bench as b


def main():
    if len(sys.argv)!=2 or not sys.platform.startswith("linux") or b.platform.machine()!="riscv64":
        sys.exit("usage on K3: python3 -B k3sm_boundary.py CPU")
    os.sched_setaffinity(0,{int(sys.argv[1])})
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_THREAD_LIMIT"):
        os.environ[k]="1"
    import numpy as np
    import triton
    from triton.backends.spine_triton.driver import CPUDriver
    driver=CPUDriver()
    triton.runtime.driver.set_active(driver)
    import k3sm_kernels as backend
    print(b.runtime_details(driver), file=sys.stderr)
    w=csv.writer(sys.stdout,lineterminator="\n")
    w.writerow(("tile","n","c","requested_grid_x","mode","sentinel","unchanged","count","guards_ok","input_ok","peak_abs","peak_mass","status"))
    for r in (1,2,4):
        for n in sorted({511*r,512*r,512*r+1,513*r}):
            for c in (33,129):
                src,x=b.region(np,n,c)
                x[:]=b.synthetic(np,n,c)
                copy=src.copy()
                ref=np.array(x,dtype=np.float64)
                ref=np.exp(ref-ref.max(axis=1,keepdims=True))
                ref/=ref.sum(axis=1,keepdims=True)
                for raw in (True,False):
                    if not raw and n<=512*r:
                        continue
                    whole,y=b.region(np,n,c)
                    go=b.launcher(backend,x,y,r,raw=raw)
                    for sentinel in (42.,-7.):
                        y.fill(sentinel)
                        go()
                        guard=bool((whole[:b.GUARD]==b.PAD).all() and (whole[-b.GUARD:]==b.PAD).all())
                        same=np.array_equal(copy,src)
                        unchanged=int((y==sentinel).sum())
                        try:
                            a,m,_=b.verify(np,whole,y,ref)
                            status="pass"
                        except RuntimeError:
                            a=m=""
                            status="unwritten" if unchanged==n*c else "invalid"
                        w.writerow([r,n,c,(n+r-1)//r,"raw" if raw else "sliced",sentinel,unchanged,n*c,
                                    int(guard),int(same),a,m,status])
                        sys.stdout.flush()
                        if not guard or not same or (status!="pass" and not raw):
                            raise RuntimeError((n,c,r,status))


if __name__=="__main__":
    main()
