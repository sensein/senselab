# Comparisons of tools

Two files for each comparison on the "Comparisons" page: `<name>.json` has the numbers, `<name>.yaml` what no program
knows. Public data only.

1. Compare the tools with `senselab.evaluation.compare`, and save `json.dumps(comparison.to_dict())` for each set of
   recordings.
2. Write `<name>.yaml`: the question, the date, the type of computer, the data, the tools, and what the comparison does
   not show. The fields are those of `Facts` in `senselab.reference._comparisons`.
   - Data with a manifest in `benchmarks/manifests/` is named by it. Other data needs a name, version, link, and license.
   - `trained_on_data` is `yes`, `no`, or `not known`. A yes or a no needs its source.
   - A tool of another project has its version, link, and licenses under `outside`. Those of senselab's tools and models
     are read from their declarations.
3. Run `scripts/record_comparison.py <name> <data>=<file> ...`. It leaves out recordings, people, and messages, and
   refuses data without a public license.
