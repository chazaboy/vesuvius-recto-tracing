# Four points to a reviewed TIFXYZ

## Try a real case

Use Python 3.13 and the dependencies in `requirements.txt`. The main surface model runs on CPU or CUDA. The compact example uses the supplied weights. For Scroll Trace comparisons, supply a local copy of the pinned upstream checkout in [CREDITS](CREDITS.md). Read its terms and the [scan agreement](https://dl.ash2txt.org/LICENSE.txt) before acquiring data. Start in the directory containing `rc14.py`.

```sh
python score14.py
python test14.py --out checks
python reproduce/inspect_one.py --case typical --root cache --out example --fetch
```

The first two commands work without scans or a network connection. The first checks the package hashes and recalculates aggregate results using only the standard library. The second writes small synthetic fixtures. In the third command, remove `--fetch` to use an existing local cache only. Keep the cache and choose a new output directory on every invocation. The reference meshes are accessed for evaluation after the proposed grid and its undo/redo have been generated.

1. Open `example/index.html`. Its first image is the measured scan. Use the link to the local viewer to toggle each surface on that cross-section. The two panels have separate UV coordinates. Match their positions on the same XY slice.
2. Click a measured texture location. The selected XYZ comes from the unshifted mesh. The viewer displays the nearest stored CT plane and its signed z difference. Click the native XY image to select that exact plane instead. Save a point. The output is a VC3D point collection. The page works from disk and has no external assets.
3. In VC3D activate the matching volume. Import `review/review-points.json` or the point you saved. Compare `input.tifxyz` and `proposed.tifxyz` as separate surfaces. Check the neighboring slices at the largest shift and both ends of the correction. Keep the input when an apparent stroke follows another wrap.
4. Inspect `counts.json` and the failure example. A single favorable section cannot establish which sheet the surface follows farther away.

```sh
python reproduce/inspect_one.py --case failure --root cache --out failure --fetch
python reproduce/inspect_one.py --case contact --scroll-trace PATH_TO_SCROLL_TRACE --root cache --out contact --fetch
```

The typical case is near the median gain over an earlier solver. The contact case was selected for a large drop in competing contacts against extended v5. The failure case was selected for residual risk. All are illustrations from evaluated data. Use the full registered panel for comparisons. These are local review tools. Figures and any possible readings remain subject to the data agreement.

## Use your own CT

For the examples below replace the file names, volume ID, physical pitch and location with values from **one scan**. Use native absolute XYZ marks, in order along a single sheet. The suggested four-click spacing is 16 voxels. Use a JSON array of four triples, a JSON object with a `marks` array, CSV with named X, Y and Z columns, or an exported VC3D points collection v1. For the latter the numeric point IDs determine order. If the file has multiple collections, give its collection name, ID or UUID with `--collection`. Check that the IDs really follow the intended path.

| Input | How to specify it |
|---|---|
| NPZ | `--ct crop.npz`. The `ct` entry is a uint8 array in ZYX order. The integer `origin` vector is XYZ. An optional Boolean `support` array records available 128³ blocks relative to the crop, in ZYX order. |
| NPY | `--ct volume.npy --origin X0 Y0 Z0` |
| Local Zarr v2 | `--ct PATH_TO_LEVEL_ZERO --bounds X0 Y0 Z0 X1 Y1 Z1`. Upper bounds are exclusive. Use a fully measured crop. |
| Sparse raw blocks | `--ct blocks.json --cache-mib 128` for commands offering that option. See `reproduce/demo_inputs.py` for the schema and checksums. Missing data are not interpreted as measured tissue. |
| Surface | Directory with `x.tif`, `y.tif`, `z.tif` in float32 and `meta.json`. The absent triplet is (−1,−1,−1). A supplied `mask.tif` must agree with coordinates. The two axes must have the same nominal spacing. |

The numeric examples use 9.362 μm, the principal study pitch. This is not a default calibration for unrelated scans. The public PHerc0332 spiral replay has its own L2 coordinates. Never combine those with a native volume without conversion. The `--volume` value must be the scan's actual ID. A generic NPZ does not prove a scan's identity.

### Make a strip, check it and revise a copy

For the strip experiment use a complete 256³ crop. Keep the guide well inside its boundaries. Give a fresh output directory to each command. The `--mode recto` option explicitly chooses the newer model. Legacy modes remain available to reproduce earlier work.

```sh
python rc14.py trace --mode recto --ct crop.npz --marks guide.json --um 9.362 --volume SCAN_ID --out strip.tifxyz
python rc14.py review --mode recto --ct crop.npz --marks guide.json --mesh existing.tifxyz --out check
python rc14.py revise --mode recto --ct crop.npz --marks guide.json --mesh existing.tifxyz --um 9.362 --out revision.tifxyz
python rc14.py undo --mesh revision.tifxyz --out restored.tifxyz
python rc14.py redo --mesh restored.tifxyz --out repeated.tifxyz
```

The input to `review` and `revise` must already be a ±64 strip sampled every two voxels on the rays generated by those four marks. Use an existing strip from a different solver or an earlier edit. Reapplying a solver to its identical output can leave nothing to revise. An unrelated mesh with matching dimensions fails the ray check. A proposal that loses a previously valid vertex is refused. This workflow preserves holes. See `fill --help` for a separate enclosed-hole workflow.

Review priority is the predicted change in support near the current and proposed positions. It is a ranking criterion. It cannot certify an error. `check.png` stores flags, including retained original review points. `change.npz` binds the before and after coordinates and the two masks. Keep the change file with its receipt and do not edit the TIFFs in place. Reversal restores coordinate and flag arrays and registration. Output directories have their own UUIDs. Older change files that did not store previous flags can recover only the corresponding legacy state.

### Check several strips from one scan

```json
{
  "volume": "SCAN_ID",
  "strips": [
    {"label":"one","ct":"one.npz","marks":"points.json","collection":"rail A","mesh":"one.tifxyz"},
    {"label":"two","ct":"two.npz","marks":"two.csv","mesh":"two.tifxyz"}
  ]
}
```

Save the manifest as `list.json`. Paths are relative to that file. Select the first two with `python rc14.py queue --list list.json --limit 2 --out review-list`. Open `review-list/index.html`. `ranking.json` uses zero-based indices. The point collection takes the researcher back to each selected location. No source is edited.

### Grow a wider patch

```sh
python rc14.py grow --ct large.npz --volume SCAN_ID --marks points.json --collection rail --um 9.362 --width 192 --out wide
python rc14.py project --ct large.npz --mesh existing.tifxyz --proposal wide/surface.tifxyz --out candidate.tifxyz
python rc14.py compare --ct large.npz --meshes existing.tifxyz candidate.tifxyz --names Input Candidate --volume SCAN_ID --xyz X Y Z --slices 33 --interval 1 --out overlay
```

For 192 voxels per side use a complete 448³ CT crop centered near the mean of the four measured positions. Inspect `wide/summary.json` to see how far the method actually grew. A failure to extend can leave a short strip. Warnings include failed returns along a second path. A warning-free sheet can still be wrong. The window holds 25 normal samples at 384 × 384 with a measured mask. Optional V3 weights add responses in two directions.

`project` uses 3D intersections with the new sheet to propose changes on an existing two-voxel grid with a different parameterization. It requires registered surfaces. Use it only for two estimates intended to represent the same sheet. It can decline a change. It will never replace the original in place. Inspect the mask, input, proposal and raw CT even if no fold was detected. Use `undo` and `redo` as above. In `compare`, only use `--allow-unregistered` when you have independently checked the origin of meshes without an ID. The option cannot override a conflicting ID. Up to four surfaces can be inspected. Each uses its own chart orientation, with one shared intensity range per view type.

For a long narrow path, use `follow --mode recto` on a 384³ crop, with the same `--ct`, `--volume`, `--marks`, `--um` and `--out` as for a strip. The longer direction follows the supplied positions. `recto-ct`, `recto-presence` and `recto-axis` are controlled variants. The latter two require VILLA and SD2. For dispersed positions, `scatter` uses a separate pinned Scroll Layers installation. The default for that command is the published Ink Slope solver. See the benchmark for the reason.

### Verify a suspected stroke

```sh
python rc14.py revisit --ct region.npz --mesh sheet.tifxyz --um 9.362 --weights READER_V3 --out evidence
python rc14.py select --tiles part1.npz part2.npz --weights FOUR_READER_MANIFEST --out orders
```

`revisit` takes a regular two-voxel surface. Use `--yx ROW COL` to place the 384-pixel window on this mesh. The optional `--focus Y X` refers instead to a pixel within that rendered window. With no focus, the task includes up to two priority locations and one low-response control. Ensure that the CT also covers the two separate 256³ crops around the new starts. An optional `--supplement` must agree where it overlaps. The original scan, original guide chart, nearby CT and Reader remain shared. Check `review.json`, `texture.png`, `changed.png`, `same.png` and both order images. A recovered response is a reason for further inspection. It does not prove a character.

`select` takes 21-plane windows in one consistent order on one chart. Each NPZ needs `ct` shaped (21,384,384) and a Boolean `valid` mask shaped (384,384). Keep separate charts separate. The frozen policy chooses depth order using observed responses, then runs a four-Reader mean. The policy and the trained family-weight experiments are separate options. No chart label is required at inference. Inspect which orders were available in each output. Zero outside the supplied mask does not denote evidence of blank papyrus.

For source versions, data terms and model credits see [CREDITS.md](CREDITS.md). Use only trusted local source checkouts. No program publishes results.
