# ExploreEssentia

Local audio experiments for potential Vinyl Listen features. The existing BPM/key work uses `scripts/essentia_experiment.py` and `data/metadata/reference-tracks.csv`. The separate Dig sound-similarity workflow is described in [the experiment plan](docs/dig-sound-similarity-experiment-plan.md).

## Dig sound-similarity experiment

The CLI compares recordings in **your own new local corpus**. It never reads the BPM/key reference dataset unless you explicitly put one of those files in the new manifest. Audio similarity is for discovery, not recording or pressing identification.

### Setup on macOS arm64

Use Python 3.13 and the project virtual environment. The installed package versions are pinned in `requirements-similarity.txt`:

```bash
.venv/bin/python -m pip install -r requirements-similarity.txt
.venv/bin/hf download m-a-p/MERT-v1-95M \
  --revision 12af15fef9d0ac838c3f475bfbbf26d2060dd4f5 \
  --local-dir models/MERT-v1-95M \
  --include README.md config.json configuration_MERT.py modeling_MERT.py preprocessor_config.json pytorch_model.bin
```

The CLI verifies the weight file and the model config, processor config, and custom Python files against the hashes in `config/similarity.example.json` before loading them. It forces the checked PyTorch weight format and loads from local files without requesting model data during inference. The [MERT model card](https://huggingface.co/m-a-p/MERT-v1-95M) lists a `cc-by-nc-4.0` license; this setup is for local experimentation. Do not infer permission for a commercial app from this prototype.

### Prepare the separate dataset

Copy the templates, then edit the local copies. They are ignored by Git:

```bash
cp docs/similarity-tracks.template.csv data/metadata/similarity-tracks.csv
cp config/similarity.example.json config/similarity.local.json
cp docs/similarity-expected-pairs.template.csv data/metadata/similarity-expected-pairs.csv
```

For a technical smoke run, add 20–30 distinct recordings. For the first blinded listening comparison, aim for 200–300 distinct recordings across 3–5 related sonic areas. See the plan for grouping, anchors, and expected-pair guidance. Set `development_anchor_ids` and `heldout_anchor_ids` in `config/similarity.local.json` before freezing a listening run. The file paths may be absolute or relative to this repository. Fill the optional expected-pairs CSV **before** viewing rankings.

### Run and review

Replace `pilot-001` with a new run ID when the manifest, model layer, or analysis settings change:

```bash
.venv/bin/python scripts/similarity_experiment.py validate \
  --manifest data/metadata/similarity-tracks.csv --config config/similarity.local.json
.venv/bin/python scripts/similarity_experiment.py extract \
  --manifest data/metadata/similarity-tracks.csv --config config/similarity.local.json --run-id pilot-001
.venv/bin/python scripts/similarity_experiment.py rank --run-id pilot-001
.venv/bin/python scripts/similarity_experiment.py review --run-id pilot-001 --split development
.venv/bin/python scripts/similarity_experiment.py report --run-id pilot-001 --split development
.venv/bin/python scripts/similarity_experiment.py review --run-id pilot-001 --split heldout
.venv/bin/python scripts/similarity_experiment.py review --run-id pilot-001 --split repeats
.venv/bin/python scripts/similarity_experiment.py report --run-id pilot-001 \
  --expected-pairs data/metadata/similarity-expected-pairs.csv
```

`extract` resumes successful files within the same unchanged run and records original sample rate and channels when the source format exposes them. A changed manifest, config, or runtime needs a new run ID. `rank` computes six planned methods over the same eligible recording groups, including pooled and local scores for guided windows. It writes anonymous development, held-out, and repeat sheets with private `review-map` files. Keep the maps closed during blind listening. Run the repeat sheet in a later session. `review` verifies source hashes, uses macOS `afplay` to play anonymous centered 60-second clips or full tracks, then saves each response. Mark uncertain pairs explicitly. `report` skips incomplete anchor/method combinations instead of scoring missing ratings as zero, and shows repeat agreement when available.

If comparing MERT layers or other settings, use separate run IDs and judge **development** anchors only. Choose and freeze one configuration before opening a held-out judgment sheet. The held-out report is the final comparison; the development report is for tuning.

All run files live under `outputs/similarity/<RUN_ID>/`, which is ignored by Git. Expect `manifest-snapshot.csv`, `run-config.json`, `environment.json`, `features.jsonl`, `windows.jsonl`, `embeddings/`, `rankings.csv`, the judgment sheets and maps, `judgments.csv` after held-out review, `metrics.csv`, and `report.md`. Development and repeat files have `-development` and `-repeats` suffixes. You can inspect `extraction-summary.json` for failures. A header-only manifest produces a valid empty run and report.

### Run checks

```bash
.venv/bin/python -m pytest -q
```

The repository has no Dig similarity judgments yet. Relevance claims must wait for the dedicated dataset and blinded listening pass.
