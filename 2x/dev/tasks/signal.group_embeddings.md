# `signal.group_embeddings`

The group of each embedding, such as one per person: `label` where it is clearly in one, else a `status` of `unsure` or `left_out` with its `reason`. `nearest` and `second_nearest` name the two closest groups and do not say that the embedding is in them.

**Helps answer:** [Who is speaking, and when?](../questions/who-is-speaking-and-when/index.html)

**Used for:** Finding which embeddings are like each other, such as those of one person, and which are in no group clearly. The number of groups is the one at your `band`, not the number of people: two people are normally in one group, without a warning, when the mean similarity between their recordings is above its second number, and more recordings of them do not change that. So listen to a few turns of each group, enroll the people you know (`audio.speaker_enrollment`) and compare with them, and try a higher second number, which leaves more embeddings out.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** this task loads no model
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-signal-group-embeddings)

</div>

## What you get

### `groups` (EmbeddingGroups)

- **Units:** `label` is P0, P1, ... in order of first appearance; `similarity`, `second_similarity` and those of `may_be_one` are mean cosine similarities, from -1 to 1. `lowest_similarity`, one per group, is the lowest cosine between two of its members.
- **Time resolution:** One row per embedding. `source` is the place of its value in the list, from 0, and `row` its row in that value, always 0 for an `Embedding`; rows of `EmbeddingRows` that hold no embedding are not listed. In a pipeline that groups over records with one value each, `family.records[source]` is the recording: the records are in the order of their ids sorted as text, `visit10` before `visit2`. With several embeddings per recording as single values, `source` counts them recording by recording, in the order of the clips. `print(results.lineage('groups', 'f1'))` lists where each value of group `f1` came from. `absent_source` has the place, counted alike, of each value that was absent, such as that of a recording without what is asked for, and `absent_cause` why. A recording whose turns are absent has one place; one with an empty list of turns has none.

## Example

```python
import numpy
import senselab as sl
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import EmbeddingRows, Intervals

task = sl.signal.GroupEmbeddings(band=(0.4, 0.6))  # an example, not a recommendation: choose it for your model
files = {"visit1": "visit1.wav", "visit2": "visit2.wav", "visit10": "visit10.wav"}
dataset = sl.Dataset.from_records(
    [{"id": visit, "entities": {"family": "f1"}, "inputs": {"audio": file}} for visit, file in files.items()]
)


def grouped_families(results):
    """Print what failed, and return the families that were grouped; one failed recording stops its family."""
    for failed, fault in results.failures:
        print("failed:", getattr(failed, "id", failed), fault.message)
    ran = [(family, held) for family, held in results.groups["family"] if hasattr(held, "outputs")]
    found = [(family, held.outputs["groups"]) for family, held in ran]
    for family, groups in found:
        if isinstance(groups, Absent):  # none of the family's recordings has an embedding
            print("nothing to group:", family.value, groups.cause)
    return [(family, groups) for family, groups in found if not isinstance(groups, Absent)]


# Recordings of one speaker each: one embedding per recording, grouped within each family.
pipeline = sl.Pipeline("recordings")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
embedded = pipeline.add(sl.audio.Embeddings(), audio=audio)
grouped = pipeline.add(task, embeddings=embedded.out.embedding, over="family")
pipeline.output(groups=grouped.out.groups)
for family, groups in grouped_families(sl.run(pipeline, dataset)):
    print(family.value, groups)
    for source, label, reason in zip(groups.source, groups.label, groups.reason, strict=True):
        print(family.records[source], label or reason)
    for source, cause in zip(groups.absent_source, groups.absent_cause, strict=True):
        print(family.records[source], "has no embedding:", cause)

# Recordings of several speakers: one embedding per turn.
pipeline = sl.Pipeline("turns")
audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
turns = pipeline.add(sl.audio.Diarize(), audio=audio)
clips = pipeline.add(sl.signal.Crop(), series=audio, spans=turns.out.turns)
embedded = pipeline.add(sl.audio.Embeddings(), audio=pipeline.map(clips.out.clips))
grouped = pipeline.add(
    task,
    embeddings=pipeline.gather(embedded.out.embedding),
    over="family",  # without this line nothing fails, but each recording is grouped alone and has a P0 of its own
)
pipeline.output(groups=grouped.out.groups, extents=clips.out.extents)
results = sl.run(pipeline, dataset)
for family, groups in grouped_families(results):
    extents = {recording: results.outputs("extents")[recording] for recording in family.records}
    starts = []
    for recording, turns in extents.items():
        if isinstance(turns, Absent):  # it has no turns, and one place in the list, named by `absent_source`
            starts.append((recording, None))
        else:
            starts += [(recording, start) for start in turns.start_ns]
    for source, label, reason in zip(groups.source, groups.label, groups.reason, strict=True):
        recording, start = starts[source]
        print(recording, f"{start / 1e9:.1f} s", label or reason)
    for source, cause in zip(groups.absent_source, groups.absent_cause, strict=True):
        print("nothing to embed:", starts[source][0], cause)

# Many embeddings per video as one value, here made up: one of each face, and when and where each face was.
# A row without an embedding says why, and keeps its place.
gone = [numpy.nan, numpy.nan]
embedded = {
    "visit1": EmbeddingRows(vectors=[[1, 0], gone, [0, 1]], missing=(None, "too-small", None), space="mine"),
    "visit2": EmbeddingRows(vectors=[[1, 0.1]], missing=(None,), space="mine"),
}


def faces_at(seconds, boxes):
    """Return a row per face, in the order of the rows of its video's embeddings."""
    start = numpy.array(seconds) * 1_000_000_000
    return Intervals(
        start_ns=start,
        end_ns=start + 500_000_000,
        label=numpy.array(["face"] * len(start)),
        clock_id="video",
        time_step_ns=500_000_000,
        value_names=("x", "y", "width", "height"),
        value_units=("pixels",) * 4,
        values=numpy.array(boxes, dtype=float),
    )


faces = {
    "visit1": faces_at([0, 0, 7], [[40, 30, 90, 110], [300, 20, 12, 15], [280, 35, 95, 120]]),
    "visit2": faces_at([3], [[60, 40, 88, 105]]),
}
groups = sl.signal.GroupEmbeddings(band=(0.4, 0.6))(list(embedded.values())).outputs["groups"]
for source, row, label in zip(groups.source, groups.row, groups.label, strict=True):
    video = list(embedded)[source]
    print(label, video, f"{faces[video].start_ns[row] / 1e9:.1f} s", "box", faces[video].values[row])

# Embeddings you already have, here those of an earlier run by record id: one call per family.
earlier = sl.run(sl.audio.Embeddings(), dataset)
failed = {record.id for record, _ in earlier.failures}
embeddings = {visit: held for visit, held in earlier.outputs("embedding").items() if visit not in failed}
for family, visits in {"f1": ["visit1", "visit2"], "f2": ["visit10"]}.items():
    visits = [visit for visit in visits if visit in embeddings]
    groups = task([embeddings[visit] for visit in visits]).outputs["groups"]
    print(family, groups)
    print(dict(zip(visits, groups.label, strict=True)))

# Choose a `band` from people you know, three or more, with two or more recordings of each.
# One name for each person, not for a role: the parents of two families are two people.
people = {"visit1": "f1_parent", "visit2": "f1_parent", "visit10": "f2_child"}  # and so on for the others
known = {visit: embeddings[visit] for visit in people if visit in embeddings}
recordings = {visit: visit for visit in known}
# of turns, with keys such as "visit1/3": recordings = {turn: turn.split("/")[0] for turn in known}
try:
    choice = sl.evaluation.choose_band(known, {visit: people[visit] for visit in known}, recordings)
    print(choice)  # who is most alike, what to listen to, and why there is no band when there is none
    if choice.band:
        task = sl.signal.GroupEmbeddings(band=choice.band)  # try it on recordings you kept back
except ValueError as refused:
    print(refused)  # such as too few people
```

## Limits and accuracy

- Set `band`, two similarities, for your model; no model has a packaged value yet. `sl.evaluation.choose_band` suggests one from people you know, at least three with two recordings each. It names the two people who are most alike and the similarity at which they are joined. People more alike than these two may be merged. Include relatives if you study families: with only strangers known, people of a family were merged in 26.7 % of the runs of a simulation, no better than with a fixed band of 0.4 to 0.6.
- With relatives known they were merged in 2.1 % of the runs, when the new people were about as alike as the known ones. More alike people are merged far more often. In a small check with known people 0.7 alike and three in ten turns very noisy, new people were merged in 1 of 116 sets when they were 0.7 alike too, in 50 when 0.8 and in 115 when 0.9. Alike is before the noise here: the similarities measured between their recordings were 0.46, 0.53 and 0.60.
- One person had two groups in 9.8 % of the runs: look at `may_be_one`. `choose_band` gives no band in about a third of the cases where one could work, and then says who overlaps and what to do. It names recordings to listen to, for a wrong name, noise or a second voice. A run counts as merged when more than 2 % of the turns are in another person's group. All of this is on made-up vectors, not on real voices or faces.
- To choose by hand, group the known people with several second numbers. Take a `band` at which no two of them share a label, and of several such bands the one that leaves the fewest of them without a label. Do not take it from the similarities of all pairs: many pairs of unlike people hide the few that are alike. Either way, check the groups on recordings that you kept back.
- A `band` that is too low merges people into one group. One that is too high splits a person or leaves many embeddings out as `small-group`, which does not mean that the recordings are bad.
- A value is for one model. Centered embeddings and those of another model need their own.
- Faces that are small, cut by the edge, turned or blurred can end in another person's group. Leave out the small and the cut ones first, by the `face_height_read` and the box that `video.face_embeddings` gives, as its example does.
- The grouping was tested on made-up vectors only, never on real voices or faces, of adults or of children.
- People who look or sound alike, such as parents, children and siblings, can end in one group, and no line says so. A `lowest_similarity` under the first number of `band` says that two members are unlike. That there is none does not mean one person: on made-up vectors, with a band around the threshold, it missed the one mixed group.
- On made-up vectors, two people were in one group at a band of 0.4 to 0.6 when the mean similarity between their recordings was 0.64, against 0.80 between those of one person, with 6, 20 or 50 turns alike. At 0.4 to 0.7 they were not. Where three in ten turns were noisy, the mean was 0.54, and they were normally in one group all the same. A person with 6 of 185 turns whose recordings were 0.48 like another's was `left_out`, not merged; with 20 turns they had a group.
- `may_be_one` lists the closest pairs of groups. Listen to or look at both; do not merge automatically.
- A child's voice and face change. One child can become two groups, or join a sibling; this was not tested. Group recordings of about one age, and check by hand.
- Small groups are often short or noisy samples, but also people who appear briefly. `min_group_fraction` leaves them out; with 0, each counts as a group.
- `label` is empty for the rows that are `unsure` or `left_out`, and `sizes` does not count them.
- One embedding of a recording with several speakers is a mixture of them. Cut the recording into turns first, as the second example does.
- Labels are local to one list: P0 of one family, or of one call, is not P0 of another. A pipeline that gathers turns without `over` groups within each recording.
- In a pipeline, a recording that fails blocks the group it is in. `results.failures` names it: take it out of the dataset and run again.
- If the turns or the embedding of one recording could not be made at that time, its whole group is absent with that cause. Run again.
- Embeddings that can identify a person are identifying data, and the groups link the recordings of one person. Labels beside file names show who was where.

<a id="choosing-a-backend"></a>

## How it is computed

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `numpy` (stack `dsp`) | The only backend: plain clustering, no model. | this Python | cpu | - | yes | - |

This task loads no model.

<a id="api-details"></a>

## Settings and programming details

Group `embeddings` by the `band` you give: cosines under its first number are unlike, from its second on alike.

Each value is one `Embedding` or many as `EmbeddingRows`, all of one space; `source` and `row` of the result say
which value and which of its rows each embedding was. An `Absent` value, such as that of a recording that cannot be
read, is named in `absent_source` with its cause, and the others are grouped; with every value absent the result is
the first's absence, and with one whose cause is the environment's it is that absence. The embeddings are clustered
by average linkage on cosine distance, cut at the upper similarity of `band`. An embedding that fits no group
clearly is `unsure`, and one of a group that is too small is `left_out`; neither has a label. The order of the
embeddings changes only which group is `P0`. The similarity to a group is to all that were clustered in it or joined
it, the unsure ones included.

Reasons to be unsure are `not-close-enough` (less like its closest group than the upper similarity),
`nearer-another-group` (than its own), `fits-two-groups`, and `no-sure-group` (no embedding of its group is clearly
in it). A group that is left out has no name, and makes an embedding of another unsure only when it is nearer.
Reasons to be left out are `small-group`, and `no-group-near` for one that was not clustered itself and is less like
every group than the lower similarity.

`senselab.signal.group_embeddings(...)` runs the task once. `senselab.signal.GroupEmbeddings(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `embeddings` | `list[Embedded]` | The embeddings to group, all of one model: one per recording, or many rows from one recording. Give a list of Embedding, EmbeddingRows or ReducedEmbeddings, at least one. |

### Settings

Params of `signal.group_embeddings`: the `band`, the smallest group, and how much is clustered and listed.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `band` | array | required | Must be given, as no model has a packaged value yet: two cosine similarities, the smaller first, such as `(0.4, 0.6)`. From the second on, an embedding is taken as like a group, by its mean similarity to the members; under the first, as unlike it; between them it is not sure. The task's page says how to choose them for your model. |
| `min_group_fraction` | number (minimum 0, maximum 1) | `0.05` | Smallest group kept, as a fraction of all embeddings; the embeddings of a smaller one are left out. Small groups are often short or noisy samples, but also people who appear briefly. With 0 every group is kept, and each such sample counts as a group. |
| `max_clustered` | integer (minimum 2) | `2000` | Most embeddings clustered with one another; of more, a sample is clustered and the others join the group they are most similar to. Memory grows with its square. |
| `max_pairs` | integer (minimum 0) | `100` | Most pairs of groups listed in `may_be_one`, the most alike first; `may_be_one_count` counts them all. |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `numpy` | 2 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (MIT) AND (MPL-2.0) AND (MPL-2.0 AND MIT) AND (PSF-2.0) | weak | every value |

### Machine-readable

[signal.group_embeddings.json](signal.group_embeddings.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 2.
