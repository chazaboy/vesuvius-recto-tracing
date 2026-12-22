# RC14 | Evidence for a surface editor

The change that matters in this release is **where the proposed mesh goes after the four clicks**. The recto model estimates a depth distribution along each ray, holds the marks fixed and suggests which revisions deserve inspection. At inference it takes raw CT and one ordered four-point line. The reviewer can inspect the new and old meshes in a common CT section, export VC3D points and reverse a change.

[Try it locally](WORKFLOW.md) · [Measurement definitions](METHOD.md) · [All seven strip methods](STRIPS.md) · [Input sources](CREDITS.md)

## Start with a success and a failure

Use the pinned Scroll Trace v5 checkout with the contact and failure examples. Both selections were made after scoring. They illustrate the tool and cannot estimate its average effect. The default examples without a v5 checkout compare to an earlier RC14 implementation.

| Single strip, comparison to extended v5 | Hits on A before → after | Contacts with B before → after |
|---|---:|---:|
| PHerc0800, contact example | 807 → 1,595 | 268 → 0 |
| PHerc1203, failure example | 1,140 → 1,124 | 3 → 9 |

The second example is a reason to retain the source mesh. In the native XY viewer toggle the proposed surface, inspect neighboring slices and check whether a disagreement persists beyond the marked line. Each demonstration tests undo and redo on the saved coordinate and review arrays. Enter the commands from the package root with a trusted checkout at `$S`. Remove `--fetch` to work entirely from an existing cache.

```sh
python reproduce/inspect_one.py --root cache --out gain --case contact --scroll-trace "$S" --fetch
python reproduce/inspect_one.py --root cache --out loss --case failure --scroll-trace "$S" --fetch
```

## Two workflows with different winners

![Paired clocks and full completion](comparison.svg)

**Six strips per site.** The 54 additional regions span nine scans and eight physical scroll numbers. Per scan, six sites share one warmed 60-second machine budget. The clock includes saving and reopening surfaces, a common initial Reader V3 pass and two local checks, including lower responses. A site scores only if every step finishes. The assigned-area analysis counts each eligible cell once and includes no second choice. It was added after the original union analysis. Against extended v5, RC14 gained 35.462 mm² in the queue and 8.194 mm² restricted to the area supported by both at sites both completed. The smallest shared gain across all 720 common guide orders was 7.365 mm². See [the strip results](STRIPS.md) for native v5, Relay, RC11–13 and the grouped uncertainty interval.

**A single guide per site.** A second experiment reused the same 54 locations in 384³ cubes. Grow one sheet, persist it, reopen it and render a new window for bidirectional V3. Each area uses physical reference triangles. A cell needs four corner and two interior intersections within four voxels with the prescribed orientation checks. Total scoring area is 463.877 mm². Each solver may leave parts uncovered.

| Method | Sites in time | Passing mm² in time | Passing mm², all sites | Sum of largest passing components, mm² | Area with a deviation above 8 voxels, mm² | B contacts, mm² |
|---|---:|---:|---:|---:|---:|---:|
| Mounted v5 | 30 | 69.63 | 129.96 | 68.13 | 81.33 | 3.09 |
| Earlier advancing front | 42 | 145.76 | 195.90 | 114.91 | 68.98 | 1.49 |
| Ink Slope | 44 | 175.96 | 209.15 | 120.72 | 105.69 | 4.19 |
| RC14 recto | 31 | 148.19 | 262.62 | 147.66 | 33.47 | 0.86 |

Ink Slope led the single-guide clock. It also reached more area with unique intersections after completion, 436.64 versus 344.35 mm². RC14 achieved more passing area after completion. Counted only on the 343.76 mm² with unique intersections in both, its passing area increased by 88.18 mm². Removing all warned regions instead leaves 192.74 mm² passing for RC14 and 207.52 for Ink Slope. Thus elapsed time and handling of warnings can change the choice. A mixed-precision prototype was measured on development cases only. The comparison above uses full precision.

**Revisions.** The fixed seven-per-scan strip queue turned 40 of 63 extended v5 proposals into passing strips without losing a previously passing strip. Of 1,126 removed B contacts, 1,005 moved to A and 121 to neither. The edits also lost 988 A hits. In the separate whole-grid experiment local revisions on Ink Slope gained 13.227 and lost 1.564 mm². Applying the same procedure to the intact reference lost 1.915 mm². Review each proposal before adopting it.

## What is independently checked

- **Sheet identity.** The main surfaces are corrected ATLAS reconstructions. A competing surface can be a fold. Changing the four marks to a second nearby chart gave 142,781 correct responses to both guides on 153,761 common queries, versus 94,702 for extended v5. This is a sensitivity check on the same regions. In a separate 13-block PHercParis4 test with explicit instance labels, the volumetric estimator hit 551,848 target and 518 other-instance positions on 569,337 rays. Native v5 gave 541,283 and 1,830. The estimator and endpoint differ from the recto study.
- **Fiber direction.** Independent SD2 orientation estimates agreed more closely with annotated chords on PHerc0332 and Paris. The added direction channels did not consistently improve assignment relative to density alone. Deployment uses CT alone.
- **Published ink.** The nine HercuLabels canvases cover six scans of five objects. Seal predictions before evaluating ink rasters. Group 163 boxes into 146 physical location groups. Only 52 of 416 planned pairs had the required long-start inputs. Treat absent inputs as missing and retain the original denominator. The initial cores included 59,129 passing ink and 3,000 passing blank pixels. The table counts pixels in the supplied, vouched masks which also passed both long restarts at the original order.

| Long starts | Ink retained | Locations with ink | With ≥16 connected ink pixels | Blank retained |
|---|---:|---:|---:|---:|
| Extended v5 | 3,342 | 21 | 19 | 175 |
| Relay | 2,724 | 19 | 13 | 196 |
| RC14 | 5,855 | 21 | 19 | 420 |

Restricting to the 114 groups on physical numbers absent from recto fit and development gives 5,194 versus 2,880 retained ink pixels for RC14 and extended v5, 18 locations each. Exposure of third-party Readers can differ. The larger count came with more blank responses. It does not establish a gain at equal false positives.

- **Automatic ink selection.** Keep both orders available for review. On the separate manual windows the automatic policy tied the four-model mean in Paris at 19,097 hits and 2,993 false positives. On PHerc1667 it fell to 67 versus 182 hits at 2,414 false positives, below V3 at 2,010 and VILLA at 3,714. The other 48 windows used proxy labels. There is no universal automatic winner.
- **Unconfirmed signals.** In 18 follow-ups with four distant starts apiece, only one high-response region survived all four model checks at a four-voxel tolerance. Its 72 surviving pixels fell to zero at two voxels. The wider partial-context check retained 45 of the original 72. There is no transcription or independent human productivity claim.

All clock comparisons exclude manual marking, downloads, setup, evaluation and later distant checks. The experiments share hardware, previously studied scans and some source data. See [REPLAY.md](REPLAY.md) for software and data dependencies. The standard-library audit verifies recorded arithmetic and file integrity. Independent model execution requires the original inputs.
