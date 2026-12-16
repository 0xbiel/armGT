#!/bin/bash
# Logs armGT process liveness/footprint and system memory once per second, so a silent
# session exit (memory-pressure kill leaves no crash report) can be diagnosed afterwards.
#   scripts/watch_session_memory.sh [out_file]
out="${1:-/Volumes/SSD/armGT Data/logs/memory-watch.log}"
echo "# $(date) start" >> "$out"
while true; do
    ts=$(date +%H:%M:%S)
    procs=""
    for name in "MacOS/armGT" armgt-daemon armgt-game; do
        pid=$(pgrep -f "$name" | head -1)
        if [ -n "$pid" ]; then
            fp=$(footprint -p "$pid" 2>/dev/null | awk '/phys_footprint:/ {print $2 $3; exit}')
            procs+=" ${name##*/}=$pid:${fp:-?}"
        else
            procs+=" ${name##*/}=dead"
        fi
    done
    free=$(vm_stat | awk '/Pages free/ {gsub("\\.","",$3); print $3*16/1024}')
    comp=$(vm_stat | awk '/occupied by compressor/ {gsub("\\.","",$5); print $5*16/1024}')
    swap=$(sysctl -n vm.swapusage | awk '{print $6}')
    lvl=$(sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null)
    echo "$ts free=${free}MB compressor=${comp}MB swap_used=$swap pressure=$lvl$procs" >> "$out"
    sleep 1
done
