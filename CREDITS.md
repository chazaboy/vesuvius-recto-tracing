# Sources and boundaries

## Data

The experiments use [Vesuvius Challenge scans](https://scrollprize.org/data) and **EduceLab-Scrolls**. Follow the terms of the source actually used, including the [Vesuvius Challenge data server agreement](https://dl.ash2txt.org/LICENSE.txt). The license of the local software does not grant rights to the source data or to disclose text. Obtain external inputs from the publishers. Keep local figures and possible readings within authorized channels.

* For the newer scans, credit Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales, *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge.
* Data used in this work were also obtained from EduceLab-Scrolls, © EduceLab / The University of Kentucky. S. Parsons, C. S. Parker, C. Chapman, M. Hayashida and W. B. Seales (2023), [EduceLab-Scrolls. Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084).
* Geometry sources include [harmonized Scroll 1 instance labels](https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumetric-instance-labels/instance-labels-harmonized/), [fiber annotations](https://huggingface.co/scrollprize/fiber_hz_vt/tree/0905e68f14b33d1b98fd32d726f2c97607dea80c), [PHerc0332 winding annotations](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/), [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) and [corrected TIFXYZ surfaces](https://dl.ash2txt.org/datasets/surfaces/ATLAS-15k_surfaces_cleaned/). They provide different kinds of reference. A reconstructed surface can itself be wrong.
* The [ink collection](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/tree/e5db4e3708dcc9d2377953e48ec13173981775a6) provides the original IR-derived or annotated masks used in the order comparisons. The separate [Herculaneum strips](https://github.com/GreenTomato5/herculaneum-strips/tree/7c359aeee0cc6584ca9f2395c57f09da1185d6dc) are enriched for likely letters. Their reconstructed masks are a secondary check.

* The positive controls use the [HercuLabels data release](https://huggingface.co/datasets/Dreamskid/herculabels/tree/fdda70352fccc602afb8103811f32ec115f10de3) and its [canvas conventions](https://github.com/dreamskid/herculabels/tree/02375eae2d67efc199b6642a065afe61ae2e7851). Credit the original annotation authors listed with each canvas. We use published locations to measure recovery. They carry no discovery claim.

## Code

The local code is MIT-licensed. Keep the notices in this distribution. It includes the earlier Incremental CT Rendering and Surface Repair implementation in [legacy13](legacy13/README.md), with its original dependency notices, Reader V3 attribution, and portions of [zalign](https://github.com/zuhairhalawa/zalign/tree/0aeb1e3b21816dba1101c518bc79f4b850fa69de) and [zalign-unseen-eval](https://github.com/wakotow/zalign-unseen-eval/tree/b7b0958844246f6a899e15ec4010add366b68b2d). Legacy standalone instructions refer to their original release layout. The top-level checksums and study supplied here apply to RC14.

| Prior work | Use in this distribution or its comparisons |
|---|---|
| [Scroll Trace v5](https://github.com/RadmehrVafadar/scroll-trace/tree/38d6f8e437cdcd8978516e0b15588d3759ad276e) | Common public benchmark, externally loaded network, widening and local-frame comparisons. Neither its checkpoint nor its source is bundled. |
| [Ink Slope](https://github.com/andreaenea0/scroll-layers/blob/3b4d5b3365e6eeba47a93a5158b07d5053e676fe/recto/winding/ink-slope.md) | Comparison for an entire sheet from one set of marks. Loaded externally from the 22 December revision. Keep this distinct from the earlier Relay revision and the moving-frame v5 adapter. |
| [Scroll Layers](https://github.com/andreaenea0/scroll-layers/tree/7c042a1430dac863fc877a079fb76ab4ef0c7a8d) | External Relay extension and review queue. We use the authors' [first 13](https://github.com/andreaenea0/scroll-layers/blob/7c042a1430dac863fc877a079fb76ab4ef0c7a8d/recto/winding/relay-results.md) and [additional 19](https://github.com/andreaenea0/scroll-layers/blob/7c042a1430dac863fc877a079fb76ab4ef0c7a8d/recto/winding/relay-check-results.md) comparison sets separately. |
| [VILLA flat ink inference](https://github.com/ScrollPrize/villa/blob/adbc99aab32a9b3c960b4da54c25d2ccc8247433/vesuvius/src/vesuvius/ink_detection/inference/infer.py) | Reference for the optional 128-pixel adapter, default overlap, weighting and probability order. Native C++ [normalization](https://github.com/ScrollPrize/villa/blob/adbc99aab32a9b3c960b4da54c25d2ccc8247433/vc_reader/src/cpp/transforms/cpu/normalization.hpp) and neural network definition checked separately. |
| [ScrollJoin](https://github.com/MuhittinYilmazer/ScrollJoin) | Selected MIT routines from b14ab90 in `line_source.py` and `ribbon_source.py` for the long-line experiment. See [the notice](SCROLLJOIN-MIT.txt). |
| [TIFXYZ Infill](https://github.com/parallaxintel-a11y/tifxyz-infill/tree/42ba181626a1da8702aebc1f02a1c8fbaac1fa4c) | The geometric initializer is included under its [MIT notice](core14/tifxyz_infill/LICENSE). RC14 adds evidence from CT and displacement checks. |
| [Mend](https://github.com/snesan821/mend/tree/0a0b22817fec75e4d8c663670010e554479dcfd3) and [Papyrus Profile Transport](https://github.com/r-echeverri/papyrus-profile-transport/tree/aa6298e17550a49ea381e98258ee4f9980a22b8f) | External hole-filling comparisons. |
| [CT Fiber Trace](https://github.com/SYHDSGwater/ct-fiber-trace/tree/a68cc10ed16de314f620eab1cf3cad7e4a14ea83) | External comparison for linking two clicks. |
| [VILLA](https://github.com/ScrollPrize/villa/tree/066e192acc50915847102196209f1b9a5c7d4d71) | Separately obtained network definitions, [Lasagna SD2](https://huggingface.co/scrollprize/lasagna-fiber/tree/a9aaf89cc504206f4dda0f0398a4f3e263fee25f), and [seven-point sheet tracer](https://huggingface.co/scrollprize/sheet_tracer_7pt_gap60/tree/443497f0f584f6b3e414b4379c6ad4ed1d7faacc). The local adapter uses a trilinear sampler and a population z-score in lieu of vc_reader. |
| [VILLA pull request 3090](https://github.com/ScrollPrize/villa/pull/3090) | Optional comparison with the C++ inpaint and Koiter solvers at `0c775035490a37338d5e478142f39181634eaa33`. Supply the source and compile the small pipe locally. The `2182494f` revision also works with `EXCLUDED_MASK_REVISION=ON`. |
| [AndreasHad04's direction test](https://github.com/AndreasHad04/villa-apple-silicon/blob/bd1c9afd917fdaea12f69fdf4edfc574bfd290d7/bench/xs_score.py) | Larger difference between the means above and below the threshold, evaluated here on the same scores and support as the selector. See also [VILLA issue 1867](https://github.com/ScrollPrize/villa/issues/1867). |

## External Reader checkpoints

Supply them separately under their own terms. Paths can be specified in a local JSON file. The four-model ranker and repair timing tests used the first four. The later active verification replaced BHand with Inkfond. They are distinct experiments. The authors of those models did not run these comparisons. All model reductions, chart policies, adapters and measurements reported here are local.

| Reader key | Checkpoint or source |
|---|---|
| `v3` | [Domenico Russo, reader-v3.pth](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) |
| `v4` | [Domenico Russo, reader-v4.pth](https://huggingface.co/domenicor046/reader-v4/tree/56c942feb458384fc0c7848934f67f3c6d393aaf) |
| `argus` | [ruiconte, argus-v3.pth](https://huggingface.co/ruiconte/argus-v3/tree/dc8eaad65adda3722a8c57d93fb5cb98811e845b) |
| `bhand` | [Domenico Russo, reader-pu-bhand.pth](https://huggingface.co/domenicor046/scribble-pu/tree/5990815f6704d80bf65ddb0f9bd0d8d02fd95246) |
| Inkfond | [The Greek Library Team, inkfond_held0841_A.safetensors](https://github.com/l-pommeret/PHerc0358-first-letters/releases/tag/review-assets-v1) |
| Production transfer | [TequilaYuen, three production scan-transfer seeds](https://huggingface.co/TequilaYuen/vesuvius-ink-9um-cross-scroll/tree/39eab1b26c7484c2975698b03d881049f9520af6/production) |
| AJ-INK1 | [GeorgeU029, release v1.0](https://github.com/GeorgeU029/vesuvius-aj-ink1/releases/tag/v1.0), Reader continuation B at 15,000 steps. Compare with [the released code](https://github.com/GeorgeU029/vesuvius-aj-ink1/tree/2db039d287a7b29ec7b68cd15ce509c0a07a277a). |
| VILLA | [Official Ink 9 µm](https://huggingface.co/scrollprize/ink_9um) final seed 42 and 43 checkpoints, 75,000 steps |

Substantial AI assistance was used for implementation, test design, execution and documentation. This work does not report an independent user test, an expert transcription, or an award decision.
