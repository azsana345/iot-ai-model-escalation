#!/usr/bin/env bash
# Make the historical releases and runs visible to the older tests and analyses (symbolic links, nothing is copied).
#   bash scripts/link_archive.sh <path to 03_Historical_Archive>     link
#   bash scripts/link_archive.sh --remove                            remove the links again
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${1:-}" = --remove ]; then
  find datasets experiments results -maxdepth 3 -type l -delete
  exit 0
fi
A=$(cd "${1:?path to 03_Historical_Archive}" && pwd)
link() { if [ -e "$1" ] && [ ! -e "$2" ]; then mkdir -p "$(dirname "$2")"; ln -s "$1" "$2"; fi; }
link "$A/datasets" datasets/releases
for d in "$A"/preliminary_experiments/*; do
  n=$(basename "$d")
  case $n in
    scenarios) for x in "$d"/*; do link "$x" "experiments/$n/$(basename "$x")"; done ;;
    audit) for x in "$d"/*; do link "$x" "experiments/$n/$(basename "$x")"; done
           for x in "$d"/independent/*; do link "$x" "experiments/audit/independent/$(basename "$x")"; done ;;
    *) link "$d" "experiments/$n" ;;
  esac
done
link "$A/historical_results/final" results/final
link "$A/historical_results/tables" results/tables
echo "linked $A"
