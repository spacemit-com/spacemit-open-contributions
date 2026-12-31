"""NumPy interpretation of the actual stride kernel. No compiler or timing claims."""
import ast
from pathlib import Path
import numpy as np
import challenge as exp
from k3sm_host import Ops, Pointer


class Local(Ops):
    count = 1

    @classmethod
    def num_programs(cls, axis):
        if axis!=0:
            raise ValueError("unexpected axis")
        return cls.count


def body():
    path=Path(__file__).with_name("stride.py")
    tree=ast.parse(path.read_text("utf8"))
    fn,=[x for x in tree.body if isinstance(x,ast.FunctionDef)]
    fn.decorator_list=[]
    env={"tl":Local,"__builtins__":{"float":float,"range":range}}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),env)
    return env["cyclic"]


def main():
    fn=body()
    total=0
    peak=0.
    cases=set(exp.shapes(1))
    cases.update((n,c) for n in (1,2,7,9,31,33,257,515,1024,2048) for c in (1,2,37,129))
    for n,c in sorted(cases):
        x=exp.inputs(np,n,c,1)
        z=x.astype(np.float64)
        ref=np.exp(z-z.max(axis=1,keepdims=True))
        ref/=ref.sum(axis=1,keepdims=True)
        for count in sorted({min(n,limit) for limit in (8,32,512)}):
            Local.count=count
            reads=np.zeros(n*c,dtype=np.uint16)
            writes=np.zeros_like(reads)
            y=np.full_like(x,np.nan)
            source=Pointer(x.ravel(),reads=reads)
            dest=Pointer(y.ravel(),writes=writes)
            for pid in range(count):
                Local.pid=pid
                fn(source,dest,n,c,1<<(c-1).bit_length())
            delta=float(np.max(np.abs(y-ref)))
            mass=float(np.max(np.abs(y.sum(axis=1,dtype=np.float64)-1)))
            if not (np.all(reads==1) and np.all(writes==1) and delta<=2e-6 and mass<=1e-5):
                raise ValueError((n,c,count,delta,mass))
            total+=n*c
            peak=max(peak,delta)
    print("PASS host only",len(cases),"shapes",total,"outputs, peak error",peak)


if __name__=="__main__":
    main()
