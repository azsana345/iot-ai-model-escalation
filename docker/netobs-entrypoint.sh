#!/bin/sh
set -eu
: "${BRIDGES:?}" "${SNAPLEN:=128}" "${ROTATE_S:=300}"
start=$(date -u +%Y%m%dT%H%M%SZ)
for b in $BRIDGES; do
  i=0
  while [ ! -e "/sys/class/net/$b" ]; do
    i=$((i + 1)); [ "$i" -gt 120 ] && { echo "bridge $b never appeared" >&2; exit 1; }; sleep 1
  done
done
printf '{"started_utc":"%s","bridges":"%s","snaplen":%s,"rotate_s":%s,"tool":"%s","method":"tcpdump on docker bridge (real capture)"}\n' \
  "$start" "$BRIDGES" "$SNAPLEN" "$ROTATE_S" "$(tcpdump --version 2>&1 | head -1)" > "/data/capture-meta-$start.json"
pids=""
for b in $BRIDGES; do
  tcpdump -i "$b" -nn -s "$SNAPLEN" -U -Z tcpdump -G "$ROTATE_S" -w "/data/$b-%Y%m%dT%H%M%SZ.pcap" &
  pids="$pids $!"
done
trap 'kill $pids 2>/dev/null; wait' TERM INT
echo "capturing on: $BRIDGES"
wait
