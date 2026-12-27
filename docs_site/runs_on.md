# Runs on

This page says on which recordings each tool ran. **It measures no accuracy: a tool can run on everything and be wrong
on all of it**, and one that refuses a recording it cannot handle does well. Nothing here says that one tool is better
than another.

Each tool is a task on one of its backends, with one of its models and the params of the task's example, or the nearest
ones the backend takes. It was tried on
short recordings made by senselab, one for each way a recording can be hard, and on a few real ones. The words mean:

- **ran**: it gave an output, which nobody looked at;
- **ran, but gave nothing**: its output has no text, no row and no item, which can be right, as for a silence;
- **refused**: it said that it does not take the recording;
- **absent**: it said that there is nothing to give;
- **failed**: it broke with an error;
- **too slow**: it was stopped after 15 minutes;
- **not tried**: it was given up before, or a tool that makes its input gave none.

A tool that could not run where it was tried, for want of a GPU, of memory or of the right to use a model, says nothing
here: it is not run yet.

Tools that tell speakers apart were kept from the children's recordings, whose license asks not to find out who a
speaker is.

To check a tool on your own recordings, see
[`check_robustness`](api/senselab/reference/evaluation.html).

<!-- generated: runs_on -->
