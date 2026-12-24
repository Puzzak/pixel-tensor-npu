#!/usr/bin/env bash
# get_model.sh DIR: download what lfm_serve needs from Hugging Face (7.7 GB, ~480 files) into DIR.
# Run it again to resume. Sizes are checked for all files, SHA-256 for those that Hugging Face lists one for; a damaged file is fetched again once.
# DIR/model_complete exists only when everything is there and correct. Exit code 1 otherwise. Needs curl and jq.
R=xThr45hx/LFM2.5-8B-A1B-Tensor_G6
[ -n "$1" ] || { echo "usage: $0 DIR"; exit 2; }
mkdir -p "$1" && cd "$1" || exit 1
rm -f model_complete
stop() { echo "NOT COMPLETE: $1. Run this again."; exit 1; }
curl -sfL "https://huggingface.co/api/models/$R/tree/main?recursive=true" |
  jq -r '.[] | select(.type == "file" and (.path | test("^(onecall/|Tensor_G6_kernels/|[^/]*[.]gguf$)"))) | "\(.size) \(.lfs.oid // "-") \(.path)"' > .files
[ -s .files ] || stop "no file list from Hugging Face"
size() { stat -c %s "$1" 2>/dev/null || echo 0; }
missing() {   # writes the curl list of files that are absent or incomplete
  while read -r n sum f; do
    h=$(size "$f"); [ "$h" = "$n" ] && continue; [ "$h" -gt "$n" ] && rm -f "$f"
    printf 'url = "https://huggingface.co/%s/resolve/main/%s"\noutput = "%s"\n' "$R" "$f" "$f"
  done < .files > .todo
  k=$(grep -c ^url .todo); [ "$k" != 0 ]
}
download() {
  for try in 1 2 3 4 5; do
    missing || return 0
    echo "$k files to download"
    curl -fL --create-dirs -C - --parallel --parallel-max 8 --retry 5 -K .todo || sleep 5
  done
  ! missing
}
check() {     # removes damaged files
  bad=0
  while read -r n sum f; do
    [ "$sum" = - ] || [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sum" ] || { echo "damaged: $f"; rm -f "$f"; bad=$((bad+1)); }
  done < .files
  [ $bad = 0 ]
}
download || stop "$k files are missing"
echo "checking"
if ! check; then
  echo "fetching the damaged files again"
  download || stop "$k files are missing"
  check || stop "$bad files are still damaged"
fi
echo "model complete: $(wc -l < .files) files checked" > model_complete
rm -f .files .todo; cat model_complete
