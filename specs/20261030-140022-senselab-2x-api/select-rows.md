# Selecting rows: `signal.select_rows`, `signal.select_embeddings`, and `over_column`

Points 2 and 6 of the plan in [#885](https://github.com/sensein/senselab/issues/885). A tool measures, and a pipeline
selects: the rule is written in the pipeline, with its unit, and no limit is built in.

- **One rule in one place.** `signal/tasks/columns.py` has the operators, what a missing reading is, and how a column
  is read. `labels.check_rules`, `signal.summarize`, and the two tools here use it. As in `labels.check_rules`, the
  unit has to be given, so that 0.01 s and 10 ms are not confused.
- **Two tools, not one with an input that may be left out.** Every input of a tool has to be given. With one tool,
  each pipeline without embeddings would have to pass an `Absent` for them, and a pipeline can take one only from its
  records.
- **`signal.select_embeddings` returns the rows too.** Rows and embeddings are paired by their number alone. Selected
  by two calls, they would no longer belong together when the two rules differ, and nothing would say so.
- **A row without a value is left out** unless `if_missing` is set, as it does not fulfill the rule. In
  `labels.check_rules` the same param has no default, as there a missing measure is a finding.
- **A label is compared as text.** Labels are text in some results and numbers in others.
- **Rows without a value are a group of their own in `signal.summarize`**, the last one, labeled `missing`. Left out,
  they would be lost in silence, and in any other group they would change its numbers.
- **The key column stands first in the summary**, so that the next tool can select by it. Its statistics would all be
  the key itself, so they are not given.
