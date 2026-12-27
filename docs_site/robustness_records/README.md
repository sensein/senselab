# Robustness records

What became of each tool on each recording, one `<tool>.json` each, shown on the "Runs on" page. Made with
`scripts/record_robustness.py` from a checkout without local modifications; one command makes one again, with
`--task`, `--backend` and `--model`. `scripts/data/robustness_records.yaml` says what the tools are tried on.

A record has no output, no path and no host name, no message on a recording of a person, and only the status on the
children's recordings. The page marks a record made with another version of the tool, of one
that makes its inputs, of the settings or of the recordings. A tool that could not run where it was tried leaves none.
