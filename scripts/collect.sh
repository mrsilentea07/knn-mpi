#!/bin/bash
# times.csv from the job outputs: every "CSV," line, once per (job, step).
#   scripts/collect.sh src/*.out > times.csv
echo "job,step,data,part,p,thread,total,mode,n,d,compute,wait,sent_mb,maxrss_mb,buffers_mb"
grep -h '^CSV,' "$@" | cut -d, -f2- | awk -F, '!seen[$1","$2]++'
