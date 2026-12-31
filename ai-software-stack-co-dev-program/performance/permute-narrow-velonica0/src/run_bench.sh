# 1. kernel timing on one X100 and one A100 core  2. whole models with the kernel swapped through LD_PRELOAD
cd ~/nvme/permute-20261231 || exit 1; W=$HOME/nvme/ep-hand-20261230; M=$HOME/nvme/permute-20261230/mob; P=$W/spacemit-ort.riscv64.2.1.0-a4; export LD_LIBRARY_PATH=$P/lib:$W/spine-runtime.riscv64.0.7.6/lib
(taskset -c 3 timeout 45 ./grid 7 60 > kernel-x100.csv) & bash -c 'echo $$ > /proc/set_ai_thread; exec taskset -c 11 timeout 45 ./grid 7 60' > kernel-a100.csv; wait; wc -l kernel-*.csv
echo model,threads,kernel,run,ms > models.csv
r(){ timeout 8 env PERM=$1 LD_PRELOAD=$PWD/shim.so $W/ep_bench $M/m/$m.onnx ep $t 2 $n /tmp/pb1231.$m.$1 1 $M/inputs/$m.bin 2>ef.txt | grep -E '^[0-9]+,' | sed "s/^/$m,$t,$1,/" >> models.csv; }
for t in 4 1; do for m in quicksrnetsmall-float xlsr-float quicksrnetmedium-float sesr_m5-float; do n=11; [ $m = sesr_m5-float ] && n=5; for v in orig new new orig; do r $v; done; done; done
for m in quicksrnetsmall-float xlsr-float quicksrnetmedium-float sesr_m5-float; do cmp $(ls /tmp/pb1231.$m.orig.* | head -1) $(ls /tmp/pb1231.$m.new.* | head -1) && echo $m identical; done; wc -l models.csv
