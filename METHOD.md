# How the four marks constrain a sheet

A reviewer often sees several sharp CT boundaries near one guide. Even a plausible smooth fit may follow the next turn. This release includes separate estimates for two tasks. **Recto tracing** follows a marked face, evaluated against corrected surface charts. **Volumetric tracing** follows an instance, evaluated against voxels with an explicit sheet ID. A traced face and the center of an annotated layer can have different depths. Keep the choice visible to the operator. See the comparisons before using one convention for the other.

## Four marks on one face

An ordered line of four native XYZ points anchors a local frame. The input contains no other reference positions. In the fixed comparison, all methods use the same transverse samples. Native Scroll Trace v5 reaches 24 voxels on either side of the guide. Its extended run reaches 64 using the same implementation. In the short result for the new model we retain the center of the longer output. The endpoints agree but the input context differs. The wider result is the more closely matched comparison.

The local frame defines one normal ray at each position in the strip. The sampler interpolates CT intensity every voxel from −72 to +72. The output predicts a distribution over 65 possible signed depths from −64 through +64 at two-voxel intervals. A three-dimensional convolutional network combines neighboring profiles, derivatives and support with a signature measured at the guide. Correlation uses an 11-bin centered profile giving extra weight to the four marked positions. Other inputs describe proximity to the line and the supplied marks. Sampled intensities use the mean and standard deviation of observed, positive samples within this strip. A scale floor of 8 limits amplification, and normalized intensity is clipped at four standard deviations.

A separate VILLA SD2 field can supply fiber density and orientation. Its director tensor is invariant to reversing the fiber direction. Projecting it into the local frame gives a density and five directional channels. All orientation-dependent input signs must be transformed when reflecting the frame. At inference we average the restored depth distributions for four frame orientations. The portable recto estimate uses the posterior mean and pins all four original marks. Its execution only requires CT and the marks. The model weights are in `core14/recto-joint.npz`.

### Where the independent fiber evidence helped

We trained on 57 regions and selected a model on 20 development regions. The joint fit alternated CT alone, CT with density and CT with the full orientation tensor. It shared the CT sample stream with a separate CT-only fit. On the transfer panel of 54 new sites the joint model running on CT alone reached 489,928 target samples and contacted the second chart at 11 samples. The CT-only fit reached 492,772 and contacted the second chart at 38. The density and orientation controls reached 492,143 and 491,929 with 11 and 17 contacts respectively. The auxiliary controls use the local-interval decoder. Their head-to-head difference isolates the added directional channels. The gap between the main run and the CT-only fit also includes a different training recipe and decoder.

On 43 annotated PHerc0332 chords the SD2 direction was within 15 degrees in 26 cases, versus 12 for the CT direction estimate. On 47 Paris chords it was 31 versus 9. The better direction estimates did not establish a comparable improvement in sheet assignment. We keep the direction input optional. The supplied CT-only inference path incurs no SD2 inference cost.

## Is the solution following the supplied marks?

At 184 of 324 lines we could construct a second measured guide from a distinct neighboring chart. The other 140 remain outside this test. We repeated the prediction with the guide changed and checked whether *both* results reached their own reference at the same physical query. The CT, coordinate system and model were shared. This tests whether the output changes with the guide. The reference charts may be inaccurate or may describe local folds. They do not assign a winding number.

| Same two-guide query | Correct on both, out of 291,746 | Correct on both, restricted to 153,761 shared queries |
|---|---:|---:|
| Extended v5 | 113,891 | 94,702 |
| Relay | 129,136 | 98,346 |
| RC14 recto | 247,452 | 142,781 |

## Changing an existing surface

For each off-guide vertex the review queue estimates the difference between probability mass within four voxels of the proposed and old heights. The sum includes losses. A local peak in the smoothed positive part selects a review point. The choice uses no reference mesh. The original valid vertices remain valid, original gaps remain gaps and review flags are retained. If the proposal would erase a measured vertex, a fixed-grid replacement is ineligible. The user retains control over acceptance.

A model score cannot verify a layer. On a disagreement, inspect both paths in native CT beyond the suspected jump. Check more than one slice. Preserve the original mesh, the proposed folder and its change receipt. Use `project` only when transferring a proposed sheet to a different parameterization, and inspect boundary transitions. See [the workflow](WORKFLOW.md).

## Reading the measurements

- A ray counts as correct within four native voxels of A. B is usable only with a separated intersection, a 12–56 voxel gap and absolute normal cosine of at least 0.70. A contact is within four of this B. Positions matching neither remain distinct from missing predictions. Nearby rays and strips can be correlated.
- A strict strip requires at least 95% target agreement, no B contacts and at least 90% intact eligible cells. Each intact cell has four on-target vertices, edges no longer than four voxels and consistent triangle orientation. Both sides of the guide must have at least 75% measurable coverage. Each side needs a connected component spanning its reach and covering at least 80% of its eligible cells. With only one reference, the B check is unavailable.
- Area uses physical triangles on the supplied reference and each scan's actual pitch. Check four corners and two interior points per eligible cell. The two interior normals need absolute agreement of at least 0.70. Count a cell once across all six strips. The union credits any successful eligible strip. The stricter first-source rule assigns each cell before inspecting outcomes and gives no fallback. These are sums across disjoint regions. They do not describe the size of one contiguous recovered sheet.
- Clocks cover machine work after setup. Download, manual marking, evaluation and the later four-start falsification are excluded. Predicted strips and their verification are charged separately where appropriate. A site's ink verification counts only when the entire measured task finishes by its deadline. A saved response requires visual and physical review before any claim of writing.
