# Temporal RoPE

**Encoding token commitment order in masked diffusion language models**

[Read the five-page report](Temporal_RoPE.pdf) · [Attention implementation](code/temporal_rope_c1.py) · [Experiment notes and data](data/README.md) · [LaTeX source](main.tex)

A masked diffusion model can write the result of an equation before filling in its operands. Once two tokens are visible, can the model tell which one arrived first?

![Two histories of the same equation. The more recent operand is 2 in one history and 6 in the other.](figures/clocks.png)

We assign each visible token a second coordinate, the step at which the decoder committed it. The centered temporal score rotates the same queries and keys used for spatial attention and subtracts their unrotated dot product. This makes the contribution exactly zero at equal timestamps. At other time gaps the effect depends on what the two tokens represent.

## What the experiments reveal

**Order remains readable after distillation.** We held text and positions fixed, permuted three timestamps, and asked a linear probe to recover pairwise order. On 26 held-out problems, the C1 final layer reached 0.886 matched AUROC. Disabling time gave 0.500. Across three variants, the output distribution became less sensitive to timestamp changes during training, even as order remained readable.

![Matched AUROC and output sensitivity before and after 2,900 updates](figures/readout.png)

**Attention design matters.** We compared five variants on a common schedule of 2,900 updates. C1 solved 79 of 256 development problems versus 60 for the first temporal design, R1. Of the paired outcomes, 36 favored C1 and 17 favored R1. The resulting difference of 7.42 percentage points compares two temporal architectures. Accuracy relative to the original model varied across panels.

**A recent digit can help or mislead.** At 77 answer positions we replayed the same visible state with different clock inputs. In one triangle problem, the student raised the probability of the correct tens digit from 11.7% to 64.3%. In a second problem, repeating the previous digit was necessary. These were the only two changes in top-1 correctness between C1 with time enabled and disabled.

![Probability of the reference digit at the two decisions that changed correctness](figures/digits.png)

On a separate 256-question panel, switching on the clock for the same trained model changed 161 extracted answers. It corrected 31 errors and introduced 29. This motivates testing whether the model can distinguish useful reuse from a misleading repetition at a fixed state. A consistent gain in end-to-end accuracy remains an open question.

## Author contributions

Jingkai Bao designed the temporal attention architecture, implemented and ran the experiments, and analyzed the results. Yuheng Li guided experimental design and advised on controls, evaluation, and refinements to the research methods.

## Explore the experiments

| Question | Implementation | Evidence |
|---|---|---|
| How does time enter attention? | [C1 attention](code/temporal_rope_c1.py) and [training loop excerpt](code/kd_loop.py.txt) | [Five-design comparison](data/architecture.csv) |
| Does the architectural difference survive pairing? | [Paired bootstrap and exact test](code/check_pair.py) | [256 paired outcomes](data/paired256.csv) |
| How does time affect a single prediction? | [Digit replay and within-question analysis](code/check_results.py) | [Replay observations](data/replay77.csv) |
| Can a probe anticipate a token change? | [Frozen attention and five probes](code/lab1b_core.py) | [Development scores](data/flip_probes.csv) |
| Does reversing two commitments change the answer? | [Greedy decoder and branching](code/branches.py) | [Outcomes by intervention](data/branch_summary.csv) |

### Recompute the statistics

Run from the repository root with Python 3.11 or newer. The paired analysis and summary checks use the included tables and require no GPU, weights or dataset downloads.

~~~sh
python3 -m pip install numpy pandas
python3 code/check_pair.py
python3 code/check_results.py
~~~

The first script regenerates the paired summary. The second checks digit probabilities, within-question error rates, online generation, held-out comparisons and intervention outcomes against the published tables.

### Test the attention and decoding logic

~~~sh
python3 -m pip install torch
python3 code/test_lab1b.py
python3 code/test_branches.py
~~~

The CPU tests use synthetic tensors. They check rotary score algebra, zero time gaps, softmax recomputation, gate gradients and the second action after a fork. The full C1 module targets the experimental Qwen3 implementation and expects temporal metadata from the decoder. The repository contains selected research code and measurements. Full checkpoints, training infrastructure, original prompts and model generations are excluded.

### Rebuild the report

Run `sh build.sh` with XeLaTeX, TeX Gyre fonts and the packages listed in [main.tex](main.tex). The vector figures are included. The five sections live in [sections](sections/) and the project link and byline are in [settings.tex](settings.tex).

To regenerate the figures or their README previews, install ReportLab and use Poppler for the optional PNG export.

~~~sh
python3 -m pip install reportlab
python3 code/figures.py
for name in clocks recovery readout digits
do
  pdftoppm -singlefile -scale-to 1350 -png figures/$name.pdf figures/$name
done
sh build.sh
~~~

The model and research references appear on page 5 of the [report](Temporal_RoPE.pdf).

For a combined check in a fresh checkout with NumPy, pandas, PyTorch and XeLaTeX installed, run `sh verify.sh`. This also rebuilds the PDF from the included figures.
