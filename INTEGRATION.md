# v5 patch integration

1. Copy the `core` folder into the existing Django project root and merge/replace files.
2. Replace `requirements.txt` only if your current project uses the patch dependency list.
3. Do not replace `config/settings.py`.
4. Restart `runserver` and hard-refresh the browser (Ctrl+F5).

Changes in this version are intentionally limited to: one shared `coolwarm` heatmap palette across all three matrices (each measure keeps its own numerical mapping/range); removal of the Pearson sign note; a restrained home hero with the existing heatmap visual and cards retained; expanded return-distribution statistics; and expandable full-size individual-stock charts.
