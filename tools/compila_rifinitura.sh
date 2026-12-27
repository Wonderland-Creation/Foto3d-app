#!/usr/bin/env bash
# Compila server/pc/rifinitura.jar dai sorgenti dell'app: va rifatto quando cambiano mesh/*.kt o i file di engine elencati qui.
set -euo pipefail
cd "$(dirname "$0")/.."
S=app/src/main/java/it/nik/foto3d
"${KOTLINC:-kotlinc}" -nowarn -jvm-target 1.8 -include-runtime -d server/pc/rifinitura.jar $S/mesh/*.kt \
  $S/engine/{ShapeGuide,PhotoAlign,NormalAlign,NormalMap,Fidelity,SeedScreen,Thresholds,PhotoMeasure,Nape,HeadPatch,HeadFit,HandParts,FaceWarp,PhotoColor,Mechanical,Likeness}.kt server/rifinitura/*.kt
