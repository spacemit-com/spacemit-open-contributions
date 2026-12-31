# Full RVV suite on both core types, 8 shards each, then the IME2 permute tests on an A100 core.
cd ~/nvme/permute-20261231 || exit 1; export LD_LIBRARY_PATH=$HOME/nvme/ep-hand-20261230/spine-runtime.riscv64.0.7.6/lib
for i in 0 1 2 3 4 5 6 7; do
 (GTEST_TOTAL_SHARDS=8 GTEST_SHARD_INDEX=$i taskset -c $i timeout 95 ./spine_test_rvv > X$i.log 2>&1; echo $? > X$i.rc) &
 (GTEST_TOTAL_SHARDS=8 GTEST_SHARD_INDEX=$i bash -c "echo \$\$ > /proc/set_ai_thread; exec taskset -c $((8+i)) timeout 95 ./spine_test_rvv" > A$i.log 2>&1; echo $? > A$i.rc) &
done; wait
for k in X A; do echo "$k rc: $(cat $k?.rc | tr '\n' ' ') passed: $(grep -h 'PASSED' $k?.log | grep -oE '[0-9]+ test' | awk '{s+=$1} END{print s}') failed: $(grep -h '  FAILED  ' $k?.log | wc -l) skipped: $(grep -hc 'SKIPPED \] .*(' $k?.log | awk '{s+=$1} END{print s}') permute OK: $(grep -h ' OK .*Permute' $k?.log | wc -l)"; done; grep -h 'FAILED' X?.log A?.log | sort -u | head
bash -c 'echo $$ > /proc/set_ai_thread; exec taskset -c 11 timeout 20 ./spine_test_ime2 --gtest_filter=*ermute*' 2>&1 | tail -2
