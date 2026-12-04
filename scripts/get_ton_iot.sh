#!/usr/bin/env bash
set -euo pipefail
DEST="$1"
mkdir -p "$DEST"
[ -z "$(ls -A "$DEST")" ] || { echo "destination not empty: $DEST"; exit 1; }
JAR="$(mktemp)"
UA="Mozilla/5.0 (research data download)"
SHARE="https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/EvBTaetotpdGnW7rJQ8fCvYBh8063CNeY9W33MpRsarJaQ?e=yZlnxW"
curl -sS -L -A "$UA" -c "$JAR" -b "$JAR" -o /dev/null "$SHARE"
BASE="/personal/z5025758_ad_unsw_edu_au/Documents/TON_IoT datasets"
FILES=(
  "Train_Test_datasets/Train_Test_IoT_dataset/Train_Test_IoT_Fridge.csv"
  "Train_Test_datasets/Train_Test_IoT_dataset/Train_Test_IoT_Garage_Door.csv"
  "Train_Test_datasets/Train_Test_IoT_dataset/Train_Test_IoT_GPS_Tracker.csv"
  "Train_Test_datasets/Train_Test_IoT_dataset/Train_Test_IoT_Modbus.csv"
  "Train_Test_datasets/Train_Test_IoT_dataset/Train_Test_IoT_Motion_Light.csv"
  "Train_Test_datasets/Train_Test_IoT_dataset/Train_Test_IoT_Thermostat.csv"
  "Train_Test_datasets/Train_Test_IoT_dataset/Train_Test_IoT_Weather.csv"
  "Train_Test_datasets/Train_Test_Network_dataset/train_test_network.csv"
)
for f in "${FILES[@]}"; do
  src=$(python3 -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1]))' "$BASE/$f")
  out="$DEST/$f"
  mkdir -p "$(dirname "$out")"
  code=$(curl -sS -L -A "$UA" -c "$JAR" -b "$JAR" -w '%{http_code}' -o "$out" \
         "https://unsw-my.sharepoint.com/personal/z5025758_ad_unsw_edu_au/_layouts/15/download.aspx?SourceUrl=$src")
  printf '%s  %s  %s\n' "$code" "$(stat -c %s "$out")" "$f"
done
rm -f "$JAR"
