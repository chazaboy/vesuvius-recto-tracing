# RC14 · Trace and repair a papyrus surface from four marks

[Results and failure cases](RESULTS.md)  ·  [Try a reversible edit](WORKFLOW.md)  ·  [Reproduce the measurements](REPLAY.md)

Extend a short line of measured XYZ positions through a scroll CT, inspect the result in native slices and propose a **reversible** change to a TIFXYZ mesh. The default input for the new recto model is CT plus four ordered points. It needs no reference surface, segmentation volume, fiber model, ink score or precomputed winding index during tracing.

**Start with [the workflow](WORKFLOW.md).** It covers VC3D point collections, a small real example, whole patches, proposed changes, undo and redo. [How the solver works](METHOD.md) explains which face the weights target. [The paired comparison](STRIPS.md) gives the time budget, every baseline, common-support checks and limits. [Sources and credits](CREDITS.md) identifies the external data and methods.

![Passing area for six-guide and one-guide workflows. RC14 leads the six-guide test, while Ink Slope leads the timed one-guide test.](comparison.svg)

## Run a small comparison

Use a clean Python 3.13 environment with a PyTorch build for your device and the packages in [requirements.txt](requirements.txt). Start in this directory. The aggregate audit needs only the Python standard library. Check each input's [terms](https://dl.ash2txt.org/LICENSE.txt) before requesting scan data. The example downloads missing official inputs into your cache only when given `--fetch`. No Reader download is needed for this example.

```sh
python score14.py
python test14.py --out checks
python reproduce/inspect_one.py --case typical --root cache --out example --fetch
python reproduce/inspect_one.py --case failure --root cache --out failure --fetch
```

Open `example/index.html` and `failure/index.html`. The measured CT and superimposed paths let you check where an estimate leaves a boundary, where two estimates agree and where both remain questionable. Inspect each end of the proposed change. Save an XYZ location and open it with the correct scan in VC3D. For a comparison to the same nominal span in Scroll Trace v5, supply the [pinned upstream checkout](CREDITS.md) to the contact example in the workflow.

## Your own four clicks

For example, `crop.npz` contains a 256³ uint8 array called `ct` in ZYX order, plus its XYZ voxel `origin`. Choose a sheet and mark four successive points about 16 native voxels apart. Set the real scan identifier and voxel pitch. Give each command a fresh output path.

```sh
python rc14.py trace --mode recto --ct crop.npz --marks points.json --volume SCAN_ID --um 9.362 --out strip.tifxyz
python rc14.py grow --ct larger.npz --marks points.json --volume SCAN_ID --um 9.362 --width 192 --out patch
```

Use a complete larger crop for the second command. The result includes `patch/surface.tifxyz`, a native texture, review flags and a report. Use `project` for a registered grid with different coordinates and `revise --mode recto` for an existing strip on exactly the same rays. Compare source and proposed surfaces in native CT before using either. Keep the source. Use the change receipt for reversal. The tools retain older choices for replay. Give `--mode recto` explicitly on `trace`, `review`, `revise` and `follow` to select the model measured here.

## What changed on the fixed strips

On **54 new regions across nine scans** with six independently marked strips per region, 202 of 324 RC14 strips passed the continuity and reference checks. Extended Scroll Trace v5 passed 16 and Relay passed 22. On the central range of unmodified v5 the counts were 285 for the cropped RC14 prediction and 52 for v5. RC14 used additional context for that crop.

With one minute of warmed machine time per scan, including rendering and two new local checks, RC14 finished 53 sites. Extended v5 finished 48. The sum of distinct passing area assigned to one predetermined guide per cell was 62.770 versus 27.308 mm². On completed areas supported by both outputs, the gain was 8.194 mm². The latter is a closer test of the geometry. The area sums many **separate strips** across sites.

The scoring surfaces are corrected ATLAS charts. They do not settle physical winding identity. A competing chart can be a fold. In a separate one-guide replay, Ink Slope recovered more passing area in one minute, while RC14 recovered more at full completion. A response from a Reader is only a review lead. **No new transcription is claimed.** See [the comparison](STRIPS.md) for old-to-new transitions, losses, timing and the exact scope of the evidence.

## Files and reuse

See [the reproduction guide](REPLAY.md) for the study order, local dependencies, held references and wider comparisons.

- `rc14.py` is the command line. Use `python rc14.py --help` and each operation's `--help`.
- `core14/` contains the solvers and numerical weights. `legacy13/` retains earlier readers and adapters. Use the top-level entry points.
- `reproduce/` contains the training, input manifests, comparison drivers and local review tools. External readers and competitor implementations come from their own sources. Supply these separately.
- `study.json`, `score14.py` and `SHA256SUMS.txt` let you check the files and reconcile the recorded counts. Run `python score14.py --json` for machine-readable results. Raw inference requires the specified external inputs.

[MIT license](LICENSE) for the local implementation. Source data, third-party models and upstream projects retain their own terms. Do not disclose possible readings without authorization.

Developed with extensive AI assistance. No external user study is claimed.
