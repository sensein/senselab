# Intervals and p-values of classifiers (#908)

`classification_report` and `compare_classifiers` use the draws of `evaluation/resampling.py`, those of `compare`.

- **What is drawn.** Whole groups, with their predictions as they are. The scheme is that of #645: one
  `Generator.integers(0, groups, groups)` per draw, groups numbered by first appearance. On #645's test cohort, seed, and
  draws the bounds of balanced accuracy, F1, AUROC, and PR-AUC are those of its loop to 1e-12.
- **A label that is not drawn.** A draw that lacks one of the labels has no value. Its mean over labels would be one of
  other labels: with a third label in 1 of 100 people the interval of the balanced accuracy then held the true value 60 %
  of the time. #645 leaves out only draws with one label, which is the same for two labels. More than `max_undefined` of such draws: no interval.
- **Too few who differ.** `min_differing` needs a value for each group. For the metrics of labels it is the share of its
  rows of each label that is predicted wrong. For AUROC and PR-AUC it is the mean, over its rows of each label, of the
  share of the other labels' rows that a row is ranked on the wrong side of. For a difference the first classifier's
  numbers less the second's are compared, so opposite errors on two labels of one person do not cancel. A perfect ranking so has no interval, instead of one
  of width 0.
- **The p-value.** Two-sided, `min(1, 2 (1 + k) / (1 + n))`, with `n` the draws with a value and `k` the smaller count of
  those at or below 0 and those at or above 0. #645 has `2 k / n`, which is 0 when no draw crosses 0; the two differ by at
  most `2 / (n + 1)`. Adding 1 is the usual correction of a Monte Carlo p-value (Phipson and Smyth 2010).
  It is None wherever the interval is None. It is not adjusted for the number of comparisons.
- **AUROC and PR-AUC of a draw** are computed for a block of draws at once in `evaluation/_ranking.py`. scikit-learn's
  functions with `sample_weight` give the same values (tested to 1e-12) but take one draw a call. For 20,000 rows that
  was 5.9 ms a draw, 12 s for 2,000; a whole report takes 1.8 s with the block version.
- **Too few people of a label.** `min_label_groups` is 40, from `benchmarks/evaluation_few_of_a_label.py`; its derivation is
  in `config-derivations.md`. People are counted, not rows, and a person with rows of two labels counts for both. With
  more than two labels the rarest one with rows counts; that was not measured.
- **Not measured.** The minimum of 60 people in all and the coverage in the notes were measured for error rates.
- **Slow tests.** The coverage of 0 without a difference (1,000 datasets, #645's planted data, balanced accuracy) and the
  parity with #645 at 2,000 draws. Both passed in review.
- **Folds.** The models of a cross-validation share training groups, so the predictions of different folds depend on
  each other. A draw of groups takes no account of that, and no unbiased estimate of the variance of a cross-validated
  score exists (Bengio and Grandvalet 2004). The notes and the page say so; there is no correction.

## DeLong

`delong` is the method of DeLong, DeLong, and Clarke-Pearson (1988), with the parts of each row from midranks as in Sun
and Xu (2014). Neither scipy nor scikit-learn has it.

- **Checked** against the numbers the SAS/STAT guide prints for the ovarian cancer data of the 1988 paper (43 patients
  with all three tests: areas, standard errors, differences, bounds, p-values), all met to the last digit printed, and
  against the definition by all pairs on #645's 20 test cases.
- **One row per person.** The variance takes rows as independent. With several rows of a person it is too small, so such
  tables are refused. The form for clustered data (Obuchowski 1997) is not built, as `compare_classifiers` covers
  that case by drawing whole people.
- **No error, no p-value.** Two scores that rank every pair alike, or a perfect one against a constant one, have a variance
  of 0. #645 gives None there too.
- **Settings.** The coverage and `min_each`, 20 by the rule of the other minimums (`config-derivations.md`). It is
  lower than the 40 of `compare_classifiers`, whose number also covers intervals of one classifier. Nothing is drawn, so there is no seed.

## Holm

`holm` returns adjusted p-values and no decision, so it takes no level; #645's returns one for a given level. It is eight
lines, and statsmodels, which has it, is no dependency. An undefined p-value stays undefined and counts as the largest of
the family. Leaving it out would make the family smaller and the other p-values with it.
