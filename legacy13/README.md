# Incremental CT Rendering · RC13

This offline research candidate proposes a complete enclosed hole, exports one selected proposal to a separate TIFXYZ, restores its previous coordinates, and renders a series of saved revisions to VC3D-compatible overlays. All projections are predictions. Review their source XY sections and neighboring sheets before accepting a surface.

## Local checks

Use Python 3.13, NumPy, SciPy, Pillow and PyTorch. Blosc-compressed CT also needs numcodecs. The tests below use a synthetic sheet and no network or weights. The working directory must be writable.

```powershell
python -B selfcheck.py
python -B validate13.py
python -B test_axis_guard.py
python -B rc13tool.py --help
```

## Propose, inspect and undo

Inputs are a regular 20-voxel-pitch TIFXYZ with three float32 planes, positive native XYZ coordinates and (-1,-1,-1) for missing locations. A separate mask is unsupported by this repair command. Supply a local binary M7 level-2 field as a uint8 ZYX NPY with values 0 and 255. Set the origin to the field's global **level-2 XYZ** index. Supply only measured field data. Samples outside the array are marked unavailable. Examples below use the full field at the zero origin. Replace the sample gap indices with the row and column of a proposed opening.

```powershell
python -B rc13tool.py propose old.tifxyz m7.npy --origin 0 0 0 --out gaps.npz
python -B rc13tool.py apply old.tifxyz gaps.npz 73 70 --out review.tifxyz
python -B rc13tool.py undo review.tifxyz --out restored.tifxyz
```

The proposal step does not edit a mesh. Applications verify the original geometry hash, completeness, local shape and contact constraints. A fresh copy contains just XYZ, geometric metadata and a reversible receipt. Undo restores the original coordinate arrays. Keep the source for its original metadata, ancillary files and editing history. Existing destinations are refused. Agreement with local shape or M7 does not establish physical sheet identity.

## Preview a saved sequence

Use [Reader V3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46). Weights and data are separate. Convert the pinned checkpoint with the bundled converter. Supply the actual level-zero CT **array directory** with a Zarr v2 .zarray, uint8 ZYX chunks and no filters. Keep the chart, CT, region, layer order and calibration fixed across revisions. The region uses native UV x, y, width and height. The pitch is in micrometres. Use direction 1 or -1 as established on that chart.

```powershell
python -B reader/convert_reader_v3.py reader-v3.pth reader-v3.npz
python -B rc13tool.py preview CT.zarr/0 reader-v3.npz --volume-id PHerc0306B --pitch 8.64 --roi 4932 2240 384 384 --direction 1 --mesh V0.tifxyz V5R_rightend.tifxyz V0.tifxyz --mode D3o --device cuda --out inspected
```

Each revision gets a new Zarr display volume, full floating-point scores, a coverage mask and a final acceptance receipt. Discard any item missing its receipt. In VC3D use the overlay volume at the same CT origin. Unsampled pixels are not validated background. The script operates on saved snapshots. It does not modify VC3D or control the viewer. A complete supported 384×384 inference window is required. Do not substitute air for missing chunks.

The default rc11 uses the central 17 layers. D3o averages the central and ±1-layer predictions. D6 adds three aligned inputs. D6_v2 adapts competing-peak damping to native 9 µm. The experimental rc12 mode turns the two flanks by 90 degrees before inference. It regressed on some labeled materials. The new algorithms are opt-in. The separately importable axis_guard.axis_review separates missing evidence from conflicts in an additional direction.

### RC13 options

Use --mode rc13 on preview to run the center first. At least 4,096 observed pixels must remain after trimming a 24-pixel margin. When more than 0.8 probability occurs on at least 1% of that interior, the other five views are computed and blended in the original six-input order. A saved single-direction preview and offline two-direction checks use the same rule on different available evidence. The accepted receipt lists actual network calls and refined windows. Each saved sequence resets when this tool exits. This CLI verifies the input and output at the end of each revision. The timed study additionally overlaps verification with projection and reads back the compressed output.

On propose, --mode rc13 is the default. Guarded repairs require agreement with independently interpolated grid rows and columns. Geometry-only proposals are possible if the expanded boundary back-test passes. See the geometry_only flags in the NPZ. --mode rc12 keeps the previous proposal policy. Accept only one checked component into a separate copy. The reversible receipt is rc13.json. No automatic ink-based surface choice is enabled.

For research integration, progressive13.scan uses a caller-supplied clock, loader and staging callback. It completes base views before refinements and returns a selected index. Discard staged results that are absent from this index. Its input identifier must cover both CT and validity. Budget expiry prevents acceptance of late results, but it does not interrupt inference already in flight. read_hook13.predict supplies the five-view comparison for the original study harness. axis_guard.axis_review and identity13.resolve expose optional evidence checks. Model estimates are correlated. The layer model ensemble did not beat Scroll Trace v5. No third-party tracer weights, training sets or tracer programs are included.

## Scope and attribution

The program includes earlier Incremental CT Rendering and Surface Repair components, and portions of [zalign](https://github.com/zuhairhalawa/zalign/tree/0aeb1e3b21816dba1101c518bc79f4b850fa69de) and [zalign-unseen-eval](https://github.com/wakotow/zalign-unseen-eval/tree/b7b0958844246f6a899e15ec4010add366b68b2d). See LICENSE, LICENSE-Surface-Repair, reader/Reader-V3-MIT.txt, upstream/zalign/LICENSE and upstream/damp/LICENSE. Fast reuse of cubic samples with exact float32 coordinate corrections is local. The native 9 µm adaptation is a local experiment. Reader V3 was held fixed across methods. Substantial AI assistance was used for coding, testing and documentation.

This code package has no CT, weights, registrations, private reading locations or participant data. Its synthetic tests do not reproduce the original CT experiments. The study records and dataset manifests are retained separately. There is no claim of new readable text, independent adoption or verified reductions in wrong-sheet decisions.
