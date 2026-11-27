# Workbook provenance

The original executed course workbook was exported as a self-contained 62 MB HTML file. It is intentionally not committed because embedded base64 figures and WAV files make it slow to review and duplicate the curated assets in `docs/assets/`.

The production code in `src/` and `scripts/` is a modular reconstruction of the executed notebook logic. The recorded metrics are preserved in `results/metrics.json`.

To recover the embedded assets from a local copy:

```bash
python scripts/extract_workbook_assets.py /path/to/workbook.html \
  --site-assets docs/assets
```

If the original `.ipynb` becomes available, add a cleaned version here with outputs removed and keep the HTML export outside Git history or in a GitHub Release.
