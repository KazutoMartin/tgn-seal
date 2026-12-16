# Proposed revisions for CollegeMsg and Calls

These edits are suggestions. Only six tables have changed in `paper.tex`. All AP values below are means of per-run, epoch-averaged validation AP. T and I refer to transductive and inductive prediction.

## Abstract, introduction and conclusion

Replace the seven-of-eight claim wherever it describes the entire evaluation. Suggested wording follows.

> We evaluated the full ablation on four email departments and seven configurations on CollegeMsg and Calls. Combining the Transformer, attention aggregation, focal loss and recency decay improved mean validation AP over TGN-SEAL in nine of twelve dataset–prediction settings. The combination improved both measures on CollegeMsg and fell below TGN-SEAL on both measures on Calls.

Keep the original seven of eight figure when discussing email alone. In the abstract and contribution list, limit the 87–89% preprocessing share, 21–25% epoch savings, Hawkes fits and cache findings to email. Avoid implying that the Transformer always reduces inductive AP or that the same configuration wins across all networks.

## Experimental setup and appendix measurements

Add the following after the email dataset description. Counts and durations come from the processed CSV files.

> CollegeMsg contains 59,835 interactions among 1,899 nodes over approximately 194 days. Calls contains 86,315 interactions among 7,924 nodes over approximately 543 days. We evaluated TGN-SEAL, the Dense Transformer Base, attention aggregation, focal loss, two recency decay rates and combination (C) on both streams. Based on the email ablations, we limited the Flat and Layered Cache experiments and combinations (A) and (B) to email.

Use the existing CollegeMsg citation after checking the source. Confirm the provenance of `data/ml_calls.csv` before assigning a dataset citation. The filename alone does not establish that it is Reality Mining. Check the original run logs for the effective time units, hardware and hyperparameters before claiming a common setup. The saved metrics do not record all training arguments.

Replace the sentence about 220 runs and the appendix claim of five independent runs throughout.

> We report the mean and population standard deviation across five completed runs with distinct predictive histories per evaluated configuration and dataset. Thirteen of 290 runs reached the 50-epoch limit, eleven on CollegeMsg and two on email.


## Computational efficiency

> Replacing DGCNN and sparse DRNL with the uncached Transformer and vectorized DRNL reduced mean epoch time from 369.03 to 332.51 seconds on CollegeMsg (9.9%) and from 174.63 to 123.35 seconds on Calls (29.4%). Baseline preprocessing accounted for approximately 40% of the epoch on CollegeMsg and 83% on Calls. On CollegeMsg, the remainder accounted for 60% of baseline training time and 66% with the Transformer.

Qualify the discussion of CPU preprocessing as the dominant cost. The residual includes all time outside the measured preprocessing operators. Its size alone cannot identify the bottleneck. DRNL latency fell by about 55% on CollegeMsg and 66% on Calls. Restrict cache savings, hit rates, capacity sweeps and the original attention timing bound to the experiments that measured them.

The breakdown retains the paper's approximation of 400 candidate links per batch, including the final partial batch. The local logs record 34,352 training events in 172 batches for CollegeMsg and 39,343 in 197 batches for Calls.

## Self-excitation and recency calibration

In the methods, results, figure captions and appendix, scope “every benchmark” to the four email departments wherever it refers to the Hawkes analysis, half-life intervals, node ages or cache calibration. Describe λ = 0.55 as transferred from the email analysis. No corresponding fits for the new streams were available. Keep the two rates separate from the claim that a rate was estimated on a particular stream.

## Predictive performance

> The Dense Transformer Base improved both T and I on CollegeMsg and lowered both on Calls relative to TGN-SEAL. Decay at λ = 0.9 achieved the highest transductive AP on CollegeMsg (0.880), and λ = 0.55 achieved the highest inductive AP (0.878). On Calls, decay at λ = 0.9 was the strongest Transformer variant (0.936 T, 0.908 I), while TGN-SEAL led overall (0.965 T, 0.957 I). Both decay rates improved both measures over the Transformer Base on the two added streams. The empirical rate of 0.9 exceeded the email-derived rate of 0.55 in three of the four new comparisons.

Attention alone improved both measures slightly on each new stream using unrounded means. Focal loss alone had mixed effects. Combination (C) reached 0.877 T and 0.876 I on CollegeMsg and 0.914 T and 0.897 I on Calls. Remove the claim that (C) lies within 0.005 of decay at 0.55 in every column. The Calls transductive gap is approximately 0.008. Avoid claims of statistical significance from these descriptive comparisons.

## Convergence, discussion and limitations

> The Transformer Base ran for 47.2 epochs on CollegeMsg compared with 35.0 for TGN-SEAL. On Calls the corresponding means were 19.8 and 20.4. Focal loss reduced the Transformer mean to 38.4 epochs on CollegeMsg and 18.0 on Calls. Because eleven CollegeMsg runs reached the epoch cap, the observed training lengths provide limited evidence about convergence beyond 50 epochs.

Replace the paragraph presenting CollegeMsg and phone networks as future work. The extended evaluation tests predictive performance and timing on those streams. The generality of the Hawkes calibration and cache behavior remains open. In the conclusion, distinguish gains over the Transformer Base from gains over TGN-SEAL, especially on Calls.

## Verification and reruns

The final CollegeMsg results include seven verified replacements. Attention runs 1 and 4 used seeds 100 and 101. Decay 0.55 runs 2, 3 and 4 used seeds 102–104, and decay 0.9 runs 3 and 4 used seeds 105 and 106. The [audit](json_summaries/verification.json) records the seeds and SHA-256 checksums. The superseded pickles are archived in the corresponding configuration folders.

The replacements ran concurrently on one GPU. Use their AP histories and epoch counts for the ablation. Use completed isolated runs from results_v1 for timing. The three refreshed CollegeMsg JSON entries identify their timing source and flag raw per-run measurements from the shared GPU.

## Source cleanup before publication

The supplied source contains stray material before `\documentclass` and after `\end{document}`. Restore the referenced figure files and `references-v2.bib` for a full build. These items were left untouched under the tables-only instruction.
