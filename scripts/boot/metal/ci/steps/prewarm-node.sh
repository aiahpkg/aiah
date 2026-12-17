#!/usr/bin/env bash
set +e
node24=''
p=$PPID
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16; do
  [[ -n $p && $p -gt 1 ]] || break
  exe=$(readlink -f "/proc/$p/exe" 2>/dev/null)
  if [[ ${exe##*/} == Runner.Worker ]]; then
    cand="${exe%/*}/../externals/node24/bin/node"
    if [[ -r $cand ]]; then node24=$cand; break; fi
  fi
  ppid=''
  while IFS=$':\t ' read -r k v _; do
    if [[ $k == PPid ]]; then ppid=$v; break; fi
  done < "/proc/$p/status" 2>/dev/null
  [[ -n $ppid && $ppid != "$p" ]] || break
  p=$ppid
done
if [[ -z $node24 ]]; then
  for cand in /home/runner/runners/*/externals/node24/bin/node /home/runner/actions-runner/externals/node24/bin/node; do
    if [[ -r $cand ]]; then node24=$cand; break; fi
  done
fi
if [[ -n $node24 ]]; then
  size=$(stat -c %s "$node24" 2>/dev/null || echo 0)
  blocks=$(( (size + 4194303) / 4194304 ))
  for i in 0 1 2 3 4 5 6 7; do
    skip=$(( i * blocks / 8 ))
    cnt=$(( (i + 1) * blocks / 8 - skip ))
    if (( cnt > 0 )); then
      dd if="$node24" of=/dev/null bs=4M skip="$skip" count="$cnt" iflag=fullblock </dev/null >/dev/null 2>&1 &
    fi
  done
fi
