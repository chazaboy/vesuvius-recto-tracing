# Four-mark tracing on 54 additional regions

The practical task is to extend the visible face of a marked sheet without changing turns. A second task is to suggest where to check an existing surface. A reviewer can run both without the scoring meshes. This file reports the strip experiment. Wider single-guide surfaces and volume annotations are separate tests.

## What was held back

The recto fit used 57 training regions and 20 development regions from other scans. An earlier panel exposed the transfer problem. All 54 regions here are new, on scan identifiers already studied. The unit of replication is a region or a physical scroll. The hundreds of thousands of measurements within them are correlated.

The scans were PHerc0125, PHerc0175A, PHerc0800, PHerc0826, PHerc0846A, PHerc0846B, PHerc1203, PHerc1218 and PHerc1545. Each contributes six sites. Group the two PHerc0846 scans in the uncertainty analysis. At each site the inputs are a measured CT volume and six **separate** four-point guides. Each run sees one guide, sampled on the corrected ATLAS reference A. Off-guide positions of A are reserved for scoring in the tracing stage. Competing chart B was withheld until the tracing and editing outputs were frozen. A separate search stage intentionally starts from A and uses it to select and register checks.

## A fixed geometric question

Compare the same 525,623 measured off-guide rays across all 324 strips, including those from slow sites. A hit must be within four native voxels of A. A subset of 351,291 rays has a qualifying second reference. Only these can contribute a B contact. The table separately counts affected strips and strips passing the full continuity test. See [measurement rules](METHOD.md). Counts of rays can include the same physical area from multiple guides.

| Solver, ±64 | A hits | B contacts | Strips with a B contact | Passing strips |
|---|---:|---:|---:|---:|
| RC11 | 332,703 | 4,964 | 131 | 13 |
| RC12 | 345,733 | 4,484 | 106 | 20 |
| RC13 | 335,801 | 5,315 | 118 | 17 |
| Scroll Trace v5 with wider reach | 331,874 | 5,060 | 112 | 16 |
| Relay | 361,607 | 1,945 | 55 | 22 |
| Earlier RC14 solver | 362,167 | 1,421 | 49 | 17 |
| **RC14 recto** | **489,928** | **11** | **2** | **202** |

Of the 5,060 B contacts for extended v5, 4,526 move to A, 531 move to neither reference and 3 remain on B. RC14 introduces 8 further B contacts from positions matching neither. None come directly from A. This accounts for every old and new B contact. A reduction in contacts by itself would overstate the number repaired.

**Original v5 range.** On the central 198,431 rays, unmodified ±24 v5 gives 159,208 A hits, 158 B contacts and 52 passing strips. Cropping the RC14 estimate gives 194,398, 1 and 285. The compared output ranges match. RC14 retains access to its larger internal context.

## One minute for a queue of six sites

Every solver gets a fresh 60-second clock per scan after setup. The queue, original chart, Reader V3 and high and lower response checks are shared. Each task traces six strips, saves and reopens them, renders the starting chart and runs the active checks from two other guides. A partially completed site earns zero here. This measures the machine portion of a review session. It excludes data acquisition, manual work, scoring and subsequent long-distance confirmation. A positive ink response has no effect on the geometric score.

The area column assigns a cell of A to the **first eligible guide in the input order**. Failure on that guide earns zero even if another trace succeeds. This stricter analysis was added after the union measurement. It reuses the frozen outputs. The last column also requires both solvers to finish on time and support the same assigned cell. It gives the smallest net gain for RC14 over all 720 common guide orders. That column uses a different intersection for each pair.

| Solver, ±64 | Finished / 54 | A hits | B contacts | Passing strips | Assigned area, mm² | Minimum paired gain for RC14, mm² |
|---|---:|---:|---:|---:|---:|---:|
| RC11 | 21 | 128,202 | 2,044 | 10 | 10.797 | 2.698 |
| RC12 | 42 | 266,126 | 3,498 | 15 | 24.526 | 7.057 |
| RC13 | 45 | 277,062 | 4,946 | 16 | 24.850 | 6.879 |
| Extended v5 | 48 | 304,046 | 4,914 | 16 | 27.308 | 7.365 |
| Relay | 50 | 331,699 | 1,886 | 21 | 29.856 | 9.501 |
| Earlier RC14 solver | 43 | 284,320 | 1,288 | 13 | 24.768 | 6.750 |
| **RC14 recto** | **53** | **479,934** | **11** | **196** | **62.770** | — |

Against extended v5 the assigned area increases by 35.462 mm². The 95% percentile interval from 10,000 clustered resamples of eight physical numbers is +27.074 to +45.716 mm². Against Relay the gain is 32.914 mm² with a corresponding interval of +25.290 to +40.679. These intervals describe variation on this small sample and exclude uncertainty in the reference surfaces. The shared, completed and supported comparison is narrower. Its gain in the original order is 8.194 mm² over v5 and 10.421 over Relay.

On the separate short-range clock both methods finish all 54. Assigned area goes from 18.484 to 29.712 mm². The minimum shared gain across guide orders is 2.874 mm². See `reproduce/guide_order.py` and `reproduce/area_totals.py` for the alternate diagonal, credit for any successful guide and simultaneous support tests.

## Seven review slots per scan

In a separate editing experiment, rank the 36 existing strips per scan using the change in estimated CT support. Keep the original valid vertices. Review exactly seven proposals per scan. On 63 proposals from extended v5, 40 more strips pass and no passing strip becomes a failure. Of the B contacts removed, 1,005 move to A and 121 to neither. No new B contacts appear. The same edits lose 988 A hits to neither, even though there is a net gain. Check each change on the original CT before accepting it. These counts concern candidate changes awaiting researcher review.

## Limits

ATLAS is a practical external reference. Disagreement can arise from labeling errors, folds or a change of surface convention. A and B do not establish winding numbers. Passing area is summed across sites. It cannot be described as one continuous sheet recovered from a single seed. For instance identities, check the independent volumetric tests. For reading, inspect the actual texture and CT, including failures and low checks. This experiment reports no newly transcribed text.
