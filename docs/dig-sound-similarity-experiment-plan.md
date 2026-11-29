# Dig Sound Similarity: Local Experiment Plan

Status: **local CLI implemented; listening evaluation pending**. The pipeline can extract and rank a separate local corpus. It has no Dig app API, database schema, or vector index integration. Retrieval quality is unvalidated until the dedicated dataset and blind judgments are ready.

## Question and scope

Given a recording in a local collection, can we find other recordings that a listener would consider useful **sound-based discoveries** for Dig? “Useful” means worth auditioning, saving, or looking for on vinyl, not proof of the same recording, release, or pressing. The experiment uses full mixes and local files. Stem separation, URLs as audio sources, catalog ingestion, and app integration are later questions.

This study needs its own audio collection and manifest, prepared specifically for similarity retrieval. The BPM/key reference dataset belongs to `scripts/essentia_experiment.py` and is outside this experiment, including its smoke test. We can reuse suitable feature definitions in a new implementation, but will extract them afresh from the new files. Direct listening judgments will determine whether the results are useful.

## Research that changes the design

| Source | Useful finding | Consequence for this experiment |
| --- | --- | --- |
| [MERT paper](https://arxiv.org/html/2306.00107) and [95M model card](https://huggingface.co/m-a-p/MERT-v1-95M) | MERT was pretrained with five-second context and performs well on several local music tasks. The paper also averages sliding-window embeddings for longer tagging clips; its downstream window is often **30 seconds**. Its reported tasks do not establish full-track nearest-neighbor relevance. The 95M card specifies 24 kHz input and shows that layer choice matters. | Start with fixed five-second local windows, preserve their vectors, and test a 30-second window control on a smaller subset. Choose a fixed model layer on a development set; do not treat five seconds as a hard inference limit. |
| [Perceptual similarity study, 2026](https://arxiv.org/html/2601.19109) | Zero-shot CLAP and MuQ-MuLan agree reasonably with human ABX choices. The evaluation uses five-second segments from synthesized Slakh tracks; its main extension adds stems. | A text-audio model is a worthwhile **optional challenger** after the first MERT baseline. Its published results do not establish performance on long, mastered electronic or vinyl recordings. Stems remain out of scope. |
| [Pretrained audio representations for recommendation, 2024](https://arxiv.org/html/2409.08987) | Models strong at tagging/key prediction can behave differently in recommendation, and performance depends on the retrieval setup. | Pick models by local listening results, not by generic MIR leaderboard position. This paper studies recommendation, which is adjacent to, but different from, query-by-example sound similarity. |
| [Music structure analysis, 2026](https://arxiv.org/html/2603.27218) | Unsupervised structure methods compare local embeddings with novelty, repetition, and homogeneity. A more elaborate segmentation method often beats a simple novelty detector in its evaluated datasets. | A structural selector is plausible, but must earn its cost against uniform sampling. Do not call detected sections “intro,” “drop,” or “break” without labels and validation. |
| [MIREX audio music similarity task](https://music-ir.org/mirex/wiki/2013%3AAudio_Music_Similarity_and_Retrieval) | Query-by-example retrieval is judged by listeners; the task explicitly separates it from playlist recommendation. | Blind human relevance judgments are the primary measure. Track-level labels such as genre, key, or Discogs metadata are not ground truth for “sounds similar.” |
| [Discogs metadata representation study](https://ismir2022program.ismir.net/poster_243.html), cited by MERT | Editorial associations can supervise audio representations, with reported gains on music classification. | Worth revisiting if a larger permitted corpus becomes available, but classification gains do not establish sonic similarity. Keep release metadata out of this pilot’s ranking so that label/artist associations cannot masquerade as sound matches. |
| [Playlist contrastive study](https://arxiv.org/abs/2304.12257) | Playlist co-occurrence can train music representations intended for similarity. | A later comparison could ask whether listening-context similarity helps discovery; this pilot specifically measures sound resemblance, so playlist evidence is not used as a relevance label. |

These sources support **testing** the approaches, not claiming that MERT, any hybrid, or any selector will work for this collection. The MERT model card currently lists a noncommercial license and uses remote model code; inspect and pin the exact model revision before downloading/running, and revisit licensing before any product use.

## Pre-registered comparisons

Keep the audio, query set, candidate set, exclusions, and judgment pool identical across methods.

1. **Descriptor baseline:** recompute Essentia-type rhythm, dynamics, and spectral features for the dedicated similarity corpus, using the existing script's definitions where appropriate. Use corpus-fitted robust scaling and equal family weights. Treat BPM at half/double time as potentially related; leave key out of the ranking. This is an interpretable baseline, not a claim that descriptors capture the whole “vibe.”
2. **MERT uniform:** eight five-second windows per track, spread across active audio. Extract the same frozen MERT-v1-95M layer for every window, average normalized window vectors, normalize the pooled vector, and rank by cosine similarity. Choose the layer using development queries only; pin it for held-out evaluation.
3. **MERT plus local match:** use the same eight stored window vectors. Re-rank the same candidates with a symmetric, coverage-based set score: average each query window’s best candidate-window match and each candidate window’s best query-window match, trimming the single strongest match on each side. This tests whether multiple parts of two tracks agree rather than one fortunate excerpt.
4. **Feature-guided selection:** retain the same eight-window compute budget, but select them from a five-second grid using local rhythm, energy, timbre, temporal spread, and novelty features. Compare against uniform windows with both pooled cosine and local-match scores. Compute cheap selection features across the track; do not require MERT inference on every grid cell in the first pass.
5. **Light hybrid:** combine MERT and descriptor ranks using a fixed 80/20 rank-percentile blend, set on the development queries. Compare with MERT alone. Keep descriptor contributions visible; do not tune a weight on the held-out judgments.

For this small local experiment, rank every eligible track exactly in memory. An ANN index or Qdrant would add complexity without testing the core question. A 30-second MERT uniform-window control is a follow-up on a subset if five-second results are weak or unstable. A CLAP/MuQ-MuLan challenger is a later comparison if the first study justifies it.

## Corpus and labels

- **How many files to prepare:** aim for **250 distinct recordings**, with **200–300 usable recording groups** after decoding and duplicate checks. That is the recommended first listening pilot, not a published statistical minimum. At 200 candidates, a top-10 list covers about 5% of the corpus; at 30 it would cover one third. A larger pool makes retrieval more selective and gives each anchor more potential good and bad matches. Count distinct recordings, not filenames: extra remasters, edits of the same recording, and alternate transfers do not increase this target.

| New similarity corpus size | Use |
| --- | --- |
| 20–30 distinct recordings | First pipeline check for decode, windows, vectors, ranking, and report format. No relevance conclusion. |
| About 100 distinct recordings | Early manual inspection of obvious matches and failure cases. Top-10 findings remain highly sensitive to corpus composition. |
| 200–300 distinct recordings | Recommended first blinded comparison of retrieval methods, concentrated in a few related sonic areas. Start collecting judgments only after this corpus is fixed. |
| 500 or more distinct recordings | Later coverage and scaling check if the first pilot is promising. |

These tiers are project planning heuristics. For perspective, the [2013 MIREX similarity evaluation](https://music-ir.org/mirex/wiki/2013%3AAudio_Music_Similarity_and_Retrieval_Results) used 7,000 songs and 50 queries, so even the recommended local corpus supports an exploratory conclusion, not a broad performance claim.

- **Style mix:** for the first 200–300 recordings, use **3–5 related sonic areas**, with roughly **40–60 recordings in each**, plus about **20–40 bridge tracks and outliers**. For example, four areas of about 50 recordings plus 25 crossovers gives 225 distinct recordings. Select areas from the music you actually want Dig to explore; they may overlap and need not match store genre names. Within each, vary groove, tempo, instrumentation, energy, production texture, and vocals. This gives each anchor plausible near neighbors while still testing whether retrieval can cross a style boundary when the sound warrants it. Avoid spreading 250 files over a dozen unrelated genres with only a handful of examples each.
- **Finer groups within an area:** yes, a 50-recording area can contain five pockets of roughly ten tracks that you expect to resemble one another. Equally, ten selected anchor tracks can each have five handpicked likely matches; those match sets may overlap. Write down the expected **query–candidate pairs** and a short reason (for example, groove, bass texture, or atmosphere) before seeing search results. Include a few close-looking contrasts and bridge tracks: same broad style or BPM, but a sound you judge different. A clean partition where every member of a pocket is interchangeable and all other pockets are obviously unrelated would make the test too easy. Treat these pair notes as a sanity check such as recall of expected matches, not exhaustive ground truth: the search may discover convincing tracks you did not anticipate.
- **If you choose one style:** 200–300 recordings from one broad style are acceptable for a **within-style** experiment if they include meaningful substyles and sonic variation. Report that scope explicitly; the result would not tell us whether Dig can discover across genres. Conversely, a deliberately broad all-genre pilot needs a larger corpus so each area has enough candidate neighbors. These proportions are practical starting heuristics, not a literature-derived optimum. The [MIREX comparison](https://music-ir.org/mirex/wiki/2013%3AAudio_Music_Similarity_and_Retrieval) used a much larger, balanced collection across ten genres.
- **What to include:** prepare legally usable full tracks from the personal collection, including several plausibly similar recordings for each anchor and some clear contrasts. A random assortment of unrelated styles could make every method look good at coarse genre sorting while telling us little about useful sound matches. The style groups are for corpus coverage and error analysis, not ranking labels or ground truth. Record duration and source type. Keep the files local and do not publish or upload them as part of the experiment.
- **Smoke test:** use the first 20–30 files from this **new** corpus to verify decoding, feature extraction, deterministic ranking, and output format. Later grow the same dedicated corpus to the listening-pilot size before judging relevance. The existing BPM/key files and reference labels are not inputs.
- **Identity control:** group edits, remasters, duplicates, and the same recording under one `recording_group_id`; exclude the query’s group from results. Keep alternate transfers for robustness checks rather than counting them as discoveries. Artist/title and catalog metadata must not enter sound ranking.
- **Manifest:** copy `docs/similarity-tracks.template.csv` to `data/metadata/similarity-tracks.csv`, then add these new files with `track_id`, `file_path`, `recording_group_id`, `artist`, `title`, `audio_source`, `usage_basis`, `source_version_or_edit`, and optional `vinyl_release_reference`. A stable ID and exact file hash identify each analysis input. Keep `reference-tracks.csv` and its audio files specific to the BPM/key experiment.
- **Queries:** preselect **24 anchors** from the new 200–300-recording corpus before seeing model rankings: eight development anchors for layer/weight choices and 16 held-out anchors for the final comparison. Spread anchors across the chosen sonic areas and bridge tracks, including slow/fast, sparse/dense, straight/broken, instrumental/vocal, and clean/noisy material. Do not select only tracks where the first model looks good. If preparation stops below 200 distinct recordings, treat the run as exploratory and postpone the held-out comparison.

## Fixed audio protocol

1. Decode each exact source file once; record SHA-256, duration, channels, original sample rate, decoder/library versions, and errors. Use a fixed, documented stereo-to-mono rule. Preserve source audio. Feed Essentia its current 44.1 kHz mono path and resample a separate mono copy to MERT’s 24 kHz input. Do not assume these two arrays are interchangeable.
2. Use five-second windows on a 2.5-second grid for **candidate selection**, with exact start/end times. Require full windows; flag short tracks separately. For the uniform baseline, choose eight time-spread windows from usable audio. Start with no beat alignment so that uncertain BPM does not move the crop boundaries. Beat-aware crops are a later sensitivity test.
3. Apply a common quality screen for sustained near-silence, clipped/invalid decodes, and obvious leading/trailing dead air. Log every rejection and retained duration. Do not automatically discard quiet music, sparse intros, or a rough vinyl transfer merely because it is quiet or noisy. Manually inspect a sample of excluded windows.
4. Freeze the MERT checkpoint revision, processor, hidden layer, within-window temporal mean, vector normalization, inference precision, batch size, and random seeds. The model card offers 13 representation layers including the input layer; compare a small predeclared layer shortlist on development queries, then freeze one. Record machine, runtime, peak memory, and seconds per track.
5. For feature-guided selection, calculate window-level RMS, onset activity, band-energy ratios, MFCC summaries, spectral flux, and adjacent-window change. Choose representative and distinct windows across the timeline, with a cap per quarter of the track. Confirm that this selector does not merely favor loud sections. The new pipeline computes these local features; the BPM/key script still produces its original whole-track profile.
6. Keep both selected-window vectors and a pooled track vector. A single global average can erase arrangement changes, while local matching can overvalue one short coincidence. Measure both. Fit descriptor scaling on the frozen candidate corpus without listening labels, and persist the fitted scaler.

The five-second crop, 2.5-second grid, eight-window budget, layer shortlist, and 80/20 hybrid weight are experimental defaults, not values established by the papers. Record any change as a new run configuration.

## Human evaluation protocol

1. For each anchor, pool the top 10 **recording groups** from every pre-registered method. Deduplicate the pooled candidates and shuffle their presentation. Hide system, score, rank, artist, title, label, and release metadata during the first judgment. Keep a fixed candidate-audition procedure across systems: hear the anchor, audition at least one standardized 45–60 second passage of each candidate, and allow full-track playback when the excerpt is inconclusive. Log listened timestamps.
2. Judge each query–candidate pair once on `0 = unrelated`, `1 = a partial sonic connection`, `2 = clearly similar`, `3 = a strong dig recommendation`. Separately record `keeper` (would audition/save/look for it), and optional reasons: groove, timbre/texture, bass weight, energy, vocal character, or arrangement. Allow `uncertain` and a free-text note. A five-second sonic match alone is not automatically a keeper.
3. Blindly repeat a small random sample of pairs in a later session to measure judgment stability. If another listener is available, retain their ratings separately rather than silently averaging disagreement. Keep metadata/vinyl availability for a second, explicitly separate product-value pass.
4. Do not treat missing judgments as zero relevance. Use the pooled judged set to compare systems, and disclose that pooling can miss relevant tracks none of the methods surfaced.

## Analysis and decision

Primary result: mean **keepers@10** across held-out anchors, with each anchor weighted equally. Also report per-anchor changes from MERT uniform, graded `nDCG@10` on judged candidates, `similar@10` (score 2–3), duplicate/artist concentration, and disagreements between sonic similarity and keeper value. Show paired per-anchor differences and a bootstrap interval over anchors; with a small personal study, describe uncertainty rather than claiming population-level significance.

Report the descriptor-only, uniform MERT, local-match, feature-guided, and hybrid ablations separately. Inspect same-area and cross-area results, but use listener judgments rather than style agreement to score relevance. Include extraction failure rate, rejected-window reasons, runtime, memory, and a short error gallery: near-duplicate versions, same-label/artist clustering, tempo-octave confusion, quiet or noisy transfers, matched intro but mismatched main groove, and poor retrieval across styles. Compare clean master and vinyl rip of the same recording where available to see whether transfer artifacts dominate. Keep key estimates as diagnostics, not a ranking gate.

A more complex method earns a second pilot if it adds **at least one keeper in the top 10 per anchor on average** over uniform MERT on the held-out anchors, loses three or more keepers on no more than one quarter of those anchors, and the added runtime remains acceptable for a local batch. This is a decision threshold chosen for the experiment, not a statistical guarantee. If descriptor-only or uniform MERT is competitive, keep the simpler pipeline. If no method yields useful discoveries, inspect judgments and corpus coverage before trying more models or adding an index.

## Local implementation and run artifacts

The new `scripts/similarity_experiment.py` uses the dedicated similarity manifest. Its `validate`, `extract`, `rank`, `review`, and `report` commands use explicit manifest/config/run IDs and handle a header-only corpus. The implementation reuses suitable Essentia descriptor logic while analyzing the new files independently. The BPM/key dataset stays outside this workflow. See [README](../README.md) for setup and command details.

Each run under `outputs/similarity/<run-id>/` should contain:

| Artifact | Minimum contents |
| --- | --- |
| `manifest-snapshot.csv`, `run-config.json`, `environment.json` | Exact input rows and hashes; preprocessing, checkpoint revision/license, layers, windows, weights, software/hardware versions, seed. |
| `windows.jsonl`, `features.jsonl` | Window times, quality flags, selector choices, local/track descriptors, failures, and provenance. |
| `embeddings/` | Versioned selected-window and pooled vectors keyed by file hash/model/config; no source audio. |
| `rankings.csv` | Query/candidate IDs, recording groups, method, rank, component scores, and matched window timestamps. |
| `judgment-sheet.csv`, `judgments.csv` | Blinded randomized review order and separate human ratings/notes. |
| `report.md` | Per-method metrics, paired anchor comparisons, uncertainty, cost, failure cases, and a clear next decision. |

### Implementation order

Build the experiment in stages. Each stage has an output to inspect before moving on. Use only the new similarity dataset throughout.

| Stage | Work | Ready to continue when… |
| --- | --- | --- |
| 1. Check the pipeline | Create the manifest validator. Run decoding, window selection, descriptor extraction, and a simple rank on 20–30 new recordings. | Every file has a stable ID and hash; errors are recorded; repeated runs produce the same ranking. Inspect technical output only; this checks software, not similarity quality. |
| 2. Fix the evaluation set | Grow the corpus to 200–300 distinct recordings. Group duplicate versions, select 24 anchors, and lock the eight development and 16 held-out anchors. Record expected match pairs before viewing full-corpus rankings. | The manifest, recording groups, anchors, and exclusions are saved as a run snapshot. |
| 3. Establish baselines | Implement descriptor-only and uniform-window MERT ranking. Use development-anchor judgments to choose a MERT layer, then freeze the model and preprocessing. | Both baselines rank the full corpus and produce auditable window times and component scores. |
| 4. Add comparisons | Implement local-window matching, feature-guided selection with pooled and local scores, and the light hybrid. Compare settings on development anchors only. | All six planned methods can rank the **same frozen corpus**. Their configurations are locked before held-out listening. |
| 5. Listen blind | Pool and shuffle each method’s top-10 results for the held-out anchors. Export the judgment sheet from the ranking stage, then collect ratings without method or catalog details. | Each candidate in the pooled top-10 set has a judgment or an explicit `uncertain` marker. |
| 6. Analyze and decide | Generate the report with keeper rates, paired anchor results, failure cases, runtime, and the decision rule above. | The report can be reproduced from the run snapshot, rankings, and judgments. |

Only after this comparison should a 30-second MERT window or another model enter a new run. Keep that follow-up separate so it does not change the methods after held-out results are visible. Pin dependencies and remote model code before extraction.

The runnable sequence after creating a local manifest and config is:

```bash
.venv/bin/python scripts/similarity_experiment.py validate --manifest data/metadata/similarity-tracks.csv --config config/similarity.local.json
.venv/bin/python scripts/similarity_experiment.py extract --manifest data/metadata/similarity-tracks.csv --config config/similarity.local.json --run-id pilot-001
.venv/bin/python scripts/similarity_experiment.py rank --run-id pilot-001
.venv/bin/python scripts/similarity_experiment.py review --run-id pilot-001 --split development
.venv/bin/python scripts/similarity_experiment.py report --run-id pilot-001 --split development
.venv/bin/python scripts/similarity_experiment.py review --run-id pilot-001 --split heldout
.venv/bin/python scripts/similarity_experiment.py review --run-id pilot-001 --split repeats
.venv/bin/python scripts/similarity_experiment.py report --run-id pilot-001 --expected-pairs data/metadata/similarity-expected-pairs.csv
```

The config records the checkpoint and processor settings, window policy, layer, ranking weights, and anchor split. The run directory records the descriptor scaler and exact input hashes. Use a new run ID if the manifest or config changes.

When comparing MERT layers, use separate development runs and choose a layer before opening held-out judgments. The `-development` sheets and reports support that choice; the unsuffixed report is the held-out result.

Validate paths and recording groups before extraction. Resume completed work by file hash and config, record individual failures without stopping the batch, and produce a valid empty report for a zero-row manifest. Keep source files and human judgments intact so each report can be reproduced from its run directory.

## Possible Vinyl Listen follow-up

If the held-out study shows useful discoveries, test one separate Dig workflow: known recording → sound-similar recordings → independent vinyl release/availability resolution. Keep audio provenance and model/index version distinct from cover-art matching and record identification. Only then evaluate catalog coverage, permissible audio sourcing, ranking diversity, UI wording, and whether users actually save or hunt the suggested records. This experiment alone cannot establish those product outcomes.
