#!/bin/sh
# Reproduces the numbers and figures of the earlier verification study (E1, E1b) of Journal 1 from the raw results (no GPU needed).
# Usage: sh Src/run_analysis.sh (from any folder)
set -e
cd "$(dirname "$0")"
H=../Hasil
python3 analyze_e1b.py $H/results_dynamic_A.json $H/latensi.csv $H/summary_dinamis.csv $H/ablasi_bobot.csv
mv -f stats_j1.json $H/stats_j1.json
for f in img/*.png; do b=$(basename "$f" .png); mv -f "$f" "$H/${b}_en.png"; done; rmdir img
# Indonesian-labelled figures (same statistics)
python3 analyze_e1b_figuras_id.py $H/results_dynamic_A.json $H/latensi.csv $H/summary_dinamis.csv $H/ablasi_bobot.csv
mv -f img/*.png $H/ && rm -f stats_j1.json && rmdir img
rm -rf __pycache__
echo "Done: Hasil/stats_j1.json, Hasil/fig1.png and fig2.png (Indonesian labels), Hasil/fig1_en.png and fig2_en.png (English labels)"
