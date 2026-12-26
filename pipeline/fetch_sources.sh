#!/usr/bin/env bash
# Download the source datasets used by pipeline/build.py into .cache/sources (not committed).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache/sources
cd .cache/sources
fetch() {
  local repo=$1 dir=$2
  if [ -d "$dir/.git" ]; then
    git -C "$dir" pull --ff-only --depth 1
  else
    git clone --depth 1 "https://github.com/$repo.git" "$dir"
  fi
}
fetch ingibanezcarrasco/human-atlas human-atlas   # BodyParts3D 4.0 + HRA female (CC BY 4.0)
fetch ketbome/vet-atlas vet-atlas                 # cat, dog, horse, cow (see their sources.json)
du -sh ./*
