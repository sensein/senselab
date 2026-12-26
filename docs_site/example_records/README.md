# Committed example records

The records of the GPU question examples (`# runs-on: gpu`), one `<question id>.json` each, made on a cluster with
`scripts/record_example_outputs.py --runs-on gpu` from a checkout without local modifications. The docs build shows
a record only beside the example source and dataset revision it was made from, says when a call's task or backend
version, env lock or default model has changed since, and refuses a record here for an example that does not run on a
GPU. CPU examples are recorded by CI and never committed.
