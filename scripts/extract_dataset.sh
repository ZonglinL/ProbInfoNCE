#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

if [[ $# -ne 2 ]]; then
    echo "Usage: bash scripts/extract_dataset.sh DOWNLOAD_DIRECTORY DATA_ROOT" >&2
    exit 2
fi

source_dir="${1%/}"
destination="$2"
archives=("$source_dir/splits.tar.gz")
cities=("$source_dir"/*/panorama.tar.gz)
if (( ${#cities[@]} == 0 )); then
    echo "No city archives found under $source_dir" >&2
    exit 1
fi
for panorama in "${cities[@]}"; do
    city_dir="${panorama%/*}"
    archives+=("$panorama" "$city_dir/augmented.tar.gz" "$city_dir/satellite.tar.gz")
done
metadata=("$source_dir/gps_dict_same.pkl" "$source_dir/gps_dict_cross.pkl")
for file in "${archives[@]}" "${metadata[@]}"; do
    if [[ ! -f "$file" ]]; then
        echo "Missing download: $file" >&2
        exit 1
    fi
done

mkdir -p "$destination"
for archive in "${archives[@]}"; do
    echo "Extracting ${archive#"$source_dir/"}"
    tar -xzf "$archive" -C "$destination"
done
cp "${metadata[@]}" "$destination/"
