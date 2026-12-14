# Experiment notes and data guide

The tables describe historical experiments and retrospective analyses on GSM8K. Each estimate uses a specific question panel. A question can contribute hundreds of states, so uncertainty estimates resample questions. Repeated analyses on a panel share observations. The intervals do not quantify variation across training runs. Question numbers in the compact exports are local to their own panels.

## 1. Architectural comparison

[architecture.csv](architecture.csv) records strict exact-match counts. Columns beginning with u refer to 64 monitored questions at successive updates. The final column covers 256 questions, including those 64. The C2 archive reports its final result on all 256, so its separate 64-question entry is blank. The 46,400 training states were drawn from 2,528 distinct questions with no question ID overlap with the 256.

R1 applies a raw temporal term from masked queries to history keys. R2 subtracts the content term for the same pairs. C1, C2 and C3 broaden the set of interacting positions and differ in their treatment of generated padding. The score scale was 0.5. Physical padding remained masked. The target on each unresolved position was the frozen teacher distribution. Each of the 16 sampled states had equal weight in the update. Half came from correct teacher traces and half from student traces.

[paired256.csv](paired256.csv) contains one monitored-subset flag and two correctness indicators per question. The [exporter](../code/export_pair.py) documents the checks on question IDs, prompts, targets and evaluation arguments. It requires the original evaluation archive. The public [analysis](../code/check_pair.py) reproduces [paired_summary.csv](paired_summary.csv) directly. The two-sided binomial test conditions on the number of discordant pairs. Its p-values are exploratory and unadjusted. The bootstrap uses 10,000 draws, seed 20261214.

## 2. Counterfactual representation and prediction

[probe.csv](probe.csv) contains rounded results from the fixed-state experiment. At a masked query Q and event positions A and B, a ridge readout uses the concatenated hidden states to rank whether A preceded B. Normalization uses training cases only. The 28th layer was designated for reporting. The six permutations preserve the visible sequence and the multiset of times. Matched AUROC compares opposite orders within context, giving ties half credit. Balanced accuracy uses a classification threshold. The output measures are vocabulary total variation at one selected query and the fraction of changes to the top-ranked next position. The table is an aggregate export. Hidden states and fitted ridge weights are excluded.

[replay77.csv](replay77.csv) contains the same 77 positions from 38 eligible problems for each of three checkpoints. The states come from a 50-question base-model panel. Each row uses the state immediately before the original commitment. Columns beginning with lp are natural log probabilities of the reference digit. The hit columns record top-1 correctness. OFF disables the temporal term, TRUE uses the observed times and SHUFFLE reassigns them. Each row is a separate intervention. The positions cannot be concatenated to obtain a generated answer.

[mechanism_digits.csv](mechanism_digits.csv) first averages log probabilities over positions per question. The all columns count questions with every aligned position correct. [case_probabilities.csv](case_probabilities.csv) records the two changes in correctness between TRUE and OFF, identified by GSM8K train indices. The C2 checkpoints share the same examples. The [checks](../code/check_results.py) reproduce the summaries and confirm the plotted probabilities.

## 3. Repetition in historical generations

[digit_events.csv](digit_events.csv) records whether an answer digit matched the immediately preceding commitment, matched the commitment two steps earlier, appeared in the previous 16 text positions already committed, followed another digit, and was correct. We excluded the discovery questions and required an ending of the form “The answer is N”, alignable token positions and a nonnegative integer reference with the same number of digits. The sources were 1,000 training-split questions and a 500-question test subset.

[digit_within_case.csv](digit_within_case.csv) gives each question with both types of digits equal weight, as in Table 2. [digit_associations.csv](digit_associations.csv) pools individual digits and includes additional restrictions. Its n1 and n0 count repeated and other digits. These estimands have different denominators. The inclusion criteria depend on the completed output. This is an exploratory association and cannot directly serve as a decoding rule.

[arithmetic_order.csv](arithmetic_order.csv) gives a separate exploratory comparison of equation errors when a result digit precedes completion of the operands. Groups match problem, left-hand expression and final versus earlier equation. The adjusted column includes model indicators and the reported standard errors cluster by question. Multiple observations can share the same problem.

## 4. Whole-answer evaluation

[holdout_outcomes.csv](holdout_outcomes.csv) and [self_kd_holdout.csv](self_kd_holdout.csv) contain paired strict correctness flags and summaries. The 100-question development subset includes the 64 monitored questions and 36 further questions. The 500 test questions are an existing subset that has been analyzed repeatedly. FINAL refers to update 2,900 and BEST refers to the development selection. The reference for the on-versus-off comparison is the same checkpoint with time disabled.

[online256.csv](online256.csv) is a different 256-question panel with no shared question IDs with the architecture panel. The model generates a complete response in each condition. Shuffle seeds are averaged per question before comparison in [mechanism_online.csv](mechanism_online.csv). These interventions can change the full trajectory. Online reshuffling also disrupts continuity of timestamps across steps. The mean and interval columns use fractions, with 0.01 equal to one percentage point.

[mechanism_repair.csv](mechanism_repair.csv) covers a separate correction task with 113 questions and 584 targets excluded from the updates of that training round. The first term of each pair identifies the training condition, the second the clock used at evaluation. A lower negative log likelihood is better. The subset was identified retrospectively and may have earlier exposure. The parent checkpoint was already adapted.

## 5. Two complementary diagnostics

**Frozen attention.** [Lab 1B](../code/lab1b_core.py) asks whether the token predicted at the second candidate position changes after the first commitment. Its signal differs from the order probe on page 3. Each probe combines the same 28 scalar features with attention outputs. S preserves native attention, B adds an age term, G multiplies age by content similarity, R uses centered rotary interactions and RS uses constrained shuffled interactions. The implementation updates softmax normalization including keys outside the perturbed history. Each arm trained with seeds 7, 19 and 43 on 61,721 states.

[flip_probes.csv](flip_probes.csv) summarizes 16,384 development states from 224 questions with 691 changes. The BCE difference S minus R was −0.000681 with a 95% question bootstrap interval of [−0.001892, 0.000520]. R did not reliably outperform the controls. [readout_sensitivity.csv](readout_sensitivity.csv) uses the corrected fixed-R evaluation across five clock permutations. The first evaluation routed the permutation to RS and was discarded. The corrected export passed coverage and numerical checks despite an erroneous final assertion after writing. The share column measures absolute probability changes above one percentage point across state and permutation pairs.

**Commitment order.** The [branch implementation](../code/branches.py) starts two actions from the same state. Each action commits one position. AB commits A, then recomputes the token at B. BA reverses the order. PAR commits both original predictions. B_FREE commits B and returns immediately to greedy decoding. The original model has its time branch disabled. The experiment changes the order of actual decisions, whereas a timestamp swap keeps visible tokens fixed.

[branch_events.csv](branch_events.csv) and [branch_summary.csv](branch_summary.csv) distinguish text changes, changes to the extracted answer, numeric changes, corrections and regressions. In E2C the two candidates were selected by confidence. Starting with B advanced its commitment by a median of one step. The operand-first panel LAB2BR advanced B by a median of four steps. Reversing AB to BA changed five extracted answers out of 256 and two out of 96 respectively. All seven changes were between incorrect answers. The C1 and C2 rows instead compare full generation with the clock disabled and enabled.

## Scope of verification

The public scripts reproduce summary statistics from compact observation tables and run CPU fixtures. The architecture curve, representation probe, arithmetic analysis, correction study and frozen-attention metrics are archived aggregate results. Recreating those runs would require the original weights, traces and experimental environment.
