#!/usr/bin/env bash
# get_model.sh DIR: download what lfm_serve needs from Hugging Face (7.7 GB, ~480 files) into DIR.
# Run it again to resume. Sizes are checked for all files, SHA-256 for those that Hugging Face lists one for. Needs curl and jq.
R=xThr45hx/LFM2.5-8B-A1B-Tensor_G6
[ -n "$1" ] || { echo "usage: $0 DIR"; exit 2; }
mkdir -p "$1" && cd "$1" || exit 1
curl -sfL "https://huggingface.co/api/models/$R/tree/main?recursive=true" |
  jq -r '.[] | select(.type == "file" and (.path | test("^(onecall/|Tensor_G6_kernels/|[^/]*[.]gguf$)"))) | "\(.size) \(.lfs.oid // "-") \(.path)"' > .files
[ -s .files ] || { echo "no file list from Hugging Face"; exit 1; }
size() { stat -c %s "$1" 2>/dev/null || echo 0; }
for try in 1 2 3 4 5; do
  while read -r n sum f; do
    h=$(size "$f"); [ "$h" = "$n" ] && continue; [ "$h" -gt "$n" ] && rm -f "$f"
    printf 'url = "https://huggingface.co/%s/resolve/main/%s"\noutput = "%s"\n' "$R" "$f" "$f"
  done < .files > .todo
  k=$(grep -c ^url .todo); [ "$k" = 0 ] && break
  echo "$k files to download"
  curl -fL --create-dirs -C - --parallel --parallel-max 8 --retry 5 -K .todo || sleep 5
done
[ "$k" = 0 ] || { echo "$k files are still missing: run this again"; exit 1; }
echo "checking"; bad=0
while read -r n sum f; do
  [ "$sum" = - ] || [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sum" ] || { echo "damaged, removed: $f"; rm -f "$f"; bad=1; }
done < .files
[ $bad = 0 ] || { echo "run this again"; exit 1; }
rm -f .files .todo; echo "ready: $PWD"
