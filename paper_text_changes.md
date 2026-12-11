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

> We report the mean and population standard deviation across up to five completed runs per configuration and dataset. We counted identical validation AP histories, training loss histories and final test AP values once within a configuration. CollegeMsg contributed three distinct runs for attention alone, three for decay at λ = 0.9 and two for decay at λ = 0.55. All other cells used five runs. Twelve of 283 included runs reached the 50-epoch limit, ten on CollegeMsg and two on email.

Describe the smaller samples as provisional. Distinct trajectories alone cannot establish independent seeds. If the missing runs are replaced, update these counts and the two table captions.

## Computational efficiency

> Replacing DGCNN and sparse DRNL with the uncached Transformer and vectorized DRNL reduced mean epoch time from 369.03 to 332.51 seconds on CollegeMsg (9.9%) and from 174.63 to 123.35 seconds on Calls (29.4%). Baseline preprocessing accounted for approximately 40% of the epoch on CollegeMsg and 83% on Calls. On CollegeMsg, the remainder accounted for 60% of baseline training time and 66% with the Transformer.

Qualify the discussion of CPU preprocessing as the dominant cost. The residual includes all time outside the measured preprocessing operators. Its size alone cannot identify the bottleneck. DRNL latency fell by about 55% on CollegeMsg and 66% on Calls. Restrict cache savings, hit rates, capacity sweeps and the original attention timing bound to the experiments that measured them.

The breakdown retains the paper's approximation of 400 candidate links per batch, including the final partial batch. The local logs record 34,352 training events in 172 batches for CollegeMsg and 39,343 in 197 batches for Calls.

## Self-excitation and recency calibration

In the methods, results, figure captions and appendix, scope “every benchmark” to the four email departments wherever it refers to the Hawkes analysis, half-life intervals, node ages or cache calibration. Describe λ = 0.55 as transferred from the email analysis. No corresponding fits for the new streams were available. Keep the two rates separate from the claim that a rate was estimated on a particular stream.

## Predictive performance

> The Dense Transformer Base improved both T and I on CollegeMsg and lowered both on Calls relative to TGN-SEAL. Decay at λ = 0.9 achieved the highest mean AP on CollegeMsg (0.886 T, 0.883 I). On Calls it was the strongest Transformer variant (0.936 T, 0.908 I), while TGN-SEAL led overall (0.965 T, 0.957 I). Both decay rates improved both measures over the Transformer Base on the two added streams. The empirical rate of 0.9 exceeded the email-derived rate of 0.55 in all four new comparisons.

Attention alone improved both measures slightly on each new stream. Focal loss alone had mixed effects. Combination (C) reached 0.877 T and 0.876 I on CollegeMsg and 0.914 T and 0.897 I on Calls. Remove the claim that (C) lies within 0.005 of decay at 0.55 in every column. The Calls transductive gap is approximately 0.008. Avoid claims of statistical significance from these descriptive comparisons.

## Convergence, discussion and limitations

> The Transformer Base ran for 47.2 epochs on CollegeMsg compared with 35.0 for TGN-SEAL. On Calls the corresponding means were 19.8 and 20.4. Focal loss reduced the Transformer mean to 38.4 epochs on CollegeMsg and 18.0 on Calls. Because ten CollegeMsg runs reached the epoch cap, the observed training lengths provide limited evidence about convergence beyond 50 epochs.

Replace the paragraph presenting CollegeMsg and phone networks as future work. The extended evaluation tests predictive performance and timing on those streams. The generality of the Hawkes calibration and cache behavior remains open. In the conclusion, distinguish gains over the Transformer Base from gains over TGN-SEAL, especially on Calls.

## Verification and reruns

Run `.venv\Scripts\python verify_results.py results_attention` for one trusted folder or `.venv\Scripts\python verify_results.py --all --export json_summaries` to refresh both copies of the verified summaries. Exit code 1 flags issues for review even if export succeeds. The detailed [audit](json_summaries/verification.json) records every file. The unsuffixed pickle is run 0.

| CollegeMsg configuration | Kept indices | Incomplete | Same predictive history as run 0 | New distinct runs needed |
|---|---|---|---|---:|
| Attention alone | 0, 2, 3 | 1 | 4 | 2 |
| Decay 0.9 alone | 0, 1, 2 | 3 | 4 | 2 |
| Decay 0.55 alone | 0, 1 | 2 | 3, 4 | 3 |

The repeated histories differ in timing or memory records. No two files were byte-identical. Use distinct recorded seeds for the seven replacement runs. Email Dept 2 baseline run 7 was incomplete but outside the first five. Seven extra completed email baseline runs were also outside the five-run limit.

The ten `*_verified.json` files use the existing exporter's aggregation functions after filtering. Older JSON files remain unchanged. The AP, convergence, epoch breakdown, preprocessing latency, training time and DRNL tables contain the new results.

## Source cleanup before publication

The supplied source contains stray material before `\documentclass` and after `\end{document}`. Restore the referenced figure files and `references-v2.bib` for a full build. These items were left untouched under the tables-only instruction.
