# Reproducing the comparisons

## Choose a scale

Most users should start with [one real example](WORKFLOW.md) and the failure case. They use much less data than the experiments below. To inspect recorded numbers without any scan, run `python score14.py --json` from the directory containing `rc14.py`. This checks the file manifest and reconciles denominators, transitions and grouped totals. It cannot independently verify the source labels. The commands here perform new computation.

Use the exact source revisions in [CREDITS](CREDITS.md). Preserve LF endings for pinned files. Start in the package directory. Use Python without `-O` and one BLAS and OpenMP thread. Timing uses CUDA. Do not run several timed programs on the same GPU at once. All output paths belong outside the package. A complete reproduction can use tens of gigabytes. The examples below use shell variables for local paths. Supply fresh output directories. Never insert an earlier study's result files into a new run.

| Variable | Local path |
|---|---|
| `P` | Empty working directory for the second strip panel. Its verified block cache is also reusable by the 384 replay. |
| `S` | Root of the pinned Scroll Trace checkout, including the fitted v5 parameters. |
| `R` | Scroll Layers checkout with the Relay files. Verify against the source list in the comparison code. |
| `L` | Installation of Scroll Layers matching `reproduce/panel6_commit.json`. Check using `python reproduce/get_layers.py "$L"`. |
| `C` | Local PHercParis4 instance data. Use the region names and content digests in `reproduce/cubes.json`. Each region has a volume and mask NRRD. |
| `V`, `F` | VILLA source and Lasagna SD2 checkpoint for the directional controls. |
| `V3` | A verified V3 Reader file accepted by `reproduce/revisit_ct.py`. |
| `H` | Absolute path to a local build of `reproduce/normal_hits.cpp` for sheet scoring. |

All `--fetch` calls in the examples below are optional. They request missing public files. Review the source agreement first. Use an existing cache without this flag. Clocked inference does not use remote access.

## Paired strip prediction and edits

The manifest in `reproduce/replication_sites.json` supplies the primary chart sources. Only the four positions per trial and the CT reach the strip predictors. `replicate.py edits` applies the fixed ranking to existing strips and exports candidates. Fetch the comparison meshes only after prediction and proposal receipts have been written.

```sh
python reproduce/replica_access.py primary --root "$P" --fetch
python reproduce/replicate.py probe --root "$P" --scroll-trace "$S" --cubes "$C" --relay "$R" --villa "$V" --sd2 "$F"
python reproduce/replicate.py run --root "$P" --scroll-trace "$S" --cubes "$C" --relay "$R" --villa "$V" --sd2 "$F"
python reproduce/replicate.py edits --root "$P" --scroll-trace "$S" --cubes "$C" --relay "$R" --villa "$V" --sd2 "$F"
python reproduce/replica_access.py second --root "$P" --fetch
python reproduce/replicate.py grade --root "$P" --scroll-trace "$S" --cubes "$C" --relay "$R" --villa "$V" --sd2 "$F"
```

Check the full `replication/scores.json`. Do not compare timing prefixes of different lengths as if they had equal coverage. For the joint experiment, all arms perform the same initial read on the starting chart and the same checks from two new starts. The pilot selects the extra CT footprints. The scored clock performs its own inference.

```sh
python reproduce/revisit_ct.py plan --root "$P" --reader "$V3"
python reproduce/revisit_ct.py additional --root "$P" --fetch
python reproduce/joint_clock.py run --root "$P" --reader "$V3" --scroll-trace "$S" --cubes "$C" --relay "$R"
python reproduce/joint_clock.py grade --root "$P" --reader "$V3" --scroll-trace "$S" --cubes "$C" --relay "$R"
python reproduce/covered_area.py measure --root "$P"
python reproduce/area_totals.py score --root "$P"
python reproduce/area_totals.py score --root "$P" --clock
python reproduce/covered_area.py measure --root "$P" --alternate
python reproduce/area_totals.py score --root "$P" --alternate
python reproduce/area_totals.py score --root "$P" --alternate --clock
python reproduce/guide_order.py --root "$P"
```

Inspect `joint/summary.json` for completed sites and `guide_order.json` for one-source area. Under `studies.main.bands.full.Wide.timed`, compare `base.first` to `recto.first`. Then restrict to `on_both.delta`. These answer different questions. `studies.other` changes the diagonal. Chronological cutoffs will vary with hardware, other work and filesystem cache. The full-support comparison is independent of the cutoff.

## Four clicks to a wider patch

This experiment uses a single guide per site, two-sided expansion, a reopened surface, stored texture and Reader outputs on the proposed chart. The 384 trial reuses locations, so it is a replay. Treat the second strip panel as prior exposure. The score uses six checks per reference cell and native voxel pitch. Build the intersection routine separately. For Linux for example, set `H` to a new path ending in `.so`. A MinGW-w64 build example is in the source header. The library must be a trusted local build.

```sh
g++ -std=c++17 -O3 -fPIC -shared reproduce/normal_hits.cpp -o "$H"
python reproduce/sheet_assets.py prepare --replay --root "$P" --fetch
python reproduce/sheet_trial.py run --replay --root "$P" --reader "$V3" --layers "$L" --scroll-trace "$S"
python reproduce/sheet_assets.py references --replay --root "$P" --fetch
python reproduce/sheet_scores.py --replay --root "$P" --library "$H"
python reproduce/sheet_scores.py --replay --root "$P" --library "$H" --alternate
python reproduce/sheet_gallery.py --replay --root "$P" --library "$H" --out "$P/gallery"
```

The gallery uses local data. Keep its CT and any candidate writing private. Inspect the XY path at the marked depth and neighboring slices. Compare the texture and any competing contact against the other solvers using the same physical reference.

## Training and controls

`reproduce/recto_sites.json` records the training and development inputs. Use a fresh directory `T` and a separate input cache `I`. Run the CT-only fit before the joint fit so the latter can check the sample sequence.

```sh
python reproduce/recto_data.py --root "$I" --out "$T" --fetch
python reproduce/recto_fit.py fields --root "$I" --out "$T" --villa "$V" --sd2 "$F"
python reproduce/recto_fit.py fit --kind ct --root "$I" --out "$T"
python reproduce/recto_fit.py fit --kind joint --root "$I" --out "$T"
python reproduce/recto_fit.py dev --kind ct --root "$I" --out "$T"
python reproduce/recto_fit.py dev --kind joint --root "$I" --out "$T"
```

The supplied weights are pinned for evaluation. Keep newly trained weights separate. Training on different hardware may not produce byte-identical weights. The development study compares alternative decoders and auxiliary channels. The second panel is for testing. Do not reselect a checkpoint on it.

## Published ink controls

Use a separate empty directory `Q`, the external inputs above, DuckDB and sufficient storage for raw 128³ blocks. Omit `--fetch` for a prepared cache. The extra block list deliberately includes only verified CT. Do not turn an unavailable start into a blank. Preserve the pilot order and mask conventions.

```sh
python reproduce/sign_material.py grids --root "$Q" --fetch
python reproduce/sign_trial.py compose --root "$Q"
python reproduce/sign_material.py ct --root "$Q" --fetch
python reproduce/sign_trial.py trace --root "$Q" --scroll-trace "$S" --cubes "$C" --relay "$R"
python reproduce/sign_trial.py pilot --root "$Q" --reader "$V3"
python reproduce/sign_transfer.py register --root "$Q"
python reproduce/sign_material.py extra --root "$Q" --fetch
python reproduce/sign_trial.py active --root "$Q" --reader "$V3" --scroll-trace "$S" --cubes "$C" --relay "$R"
python reproduce/sign_geometry.py --root "$Q"
python reproduce/sign_repeat.py --root "$Q"
python reproduce/sign_material.py labels --root "$Q" --fetch
python reproduce/sign_scores.py --root "$Q"
python reproduce/sign_transfer.py score --root "$Q"
```

Check `repeat_counts/summary.json` for full and paired availability, `ink_scores/totals.json` for the original and grouped boxes, and `transfer/summary.json` for the number exclusion. The measured availability is specific to this [restricted acquisition](reproduce/CONTROL_COVERAGE.md). If another device gives a different pilot the registration check can stop the run. Preserve the mismatch.

## Scope of the archived code

The recorded results cover completed studies only. Additional comparison drivers include `instance_transfer.py`, `turn_check.py`, `edit_session.py`, `selector_check.py` and `resident_trial.py`. Their presence does not indicate a completed comparison or a validated default. The 120-window selector, a larger scale test and an accelerated single-guide rerun have no scored result in this archive. The two completed ink studies in the audit use the earlier 90 and 65 windows. The older sources in `reproduce/original` document the initial repair and distant recheck. See [the new starts](reproduce/RETRACE.md), [common registration](reproduce/CONTEXT.md) and [GPU conditions](reproduce/SPEED.md).
