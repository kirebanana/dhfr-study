#!/usr/bin/env bash
set -euo pipefail
work="${1:?Usage: bash experiment/download.sh WORK_DIRECTORY}"

fetch() {
    local url="$1" file="$2"
    if [[ ! -f "$file" ]]; then
        mkdir -p "$(dirname "$file")"
        curl -fsSL --retry 2 "$url" -o "$file.tmp"
        mv "$file.tmp" "$file"
    fi
}

esm() {
    local model="$1" revision="$2" directory="$3" file
    for file in config.json model.safetensors special_tokens_map.json tokenizer_config.json vocab.txt; do
        fetch "https://huggingface.co/facebook/$model/resolve/$revision/$file" "$work/$directory/$file"
    done
}

fetch "https://ndownloader.figshare.com/files/59131949" "$work/source.zip"
esm esm2_t6_8M_UR50D c731040fcd8d73dceaa04b0a8e6329b345b0f5df model
esm esm2_t12_35M_UR50D 6fbf070e65b0b7291e7bbcd451118c216cff79d8 model35
fetch "https://zenodo.org/records/6564798/files/carp_38M.pt?download=1" "$work/carp_38M.pt"
