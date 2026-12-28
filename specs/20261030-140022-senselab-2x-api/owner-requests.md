# Owner requests for senselab 2.x, verbatim, in order

The authority for the full review. Quoted as the owner wrote them; nothing paraphrased.

## 2026-10-30 (design)

1. "refactor senselab api - create a plan that takes the effort put into senselab and design an api that is easy to comprehend and use by both humans and agentic systems. both use and execution should be kept in mind alongside senselab principles of versioning/provenance/efficient+scalable execution. this includes subprocess environments, hashing models, working on local and clusters, optimization for GPU versus CPU, and optimization for inference, changing stacks (vllm, vllm-omni, transformers, etc). the goal is to be able to design clear and complex pipelines. where pipelines can be nested. being able to adapt a pipeline for an execution environment and hardware availability for a dataset (where dataset is a layout like bids on disk, or a virtual mapping held in memory). we need to keep senselab core as lightweight as possible."
2. "also many recent pipelines implemented became dataset specific rather than pipelines that can be easily re-configured for a dataset (preferred)"
3. "this will all go into a senselab 2.x release so backwards compatibility is not required."
4. "turn my requests into a set of notes so we don't forget these principles as context moves. principles should allow modifying (add/delete/update) principles to keep architectural clarity and human/agent reuse"
5. "can we get away from torch as a dependency. be realistic"
6. "also with audio/video/text processing enabled consider what unions/intersections are across such processing (and knowing subprocess envs exist)"
7. "also can senselab core be used across subprocess venvs so that install works across python versions. and one of the challenges of senselab is knowing what license a given task uses (GPL/NC/apache, etc) which needs to be very clear and machine accessible"
8. "we can drop python versions that will have gone into EOL"
9. "subprocess envs can use older versions"
10. "in terms of API does a scikit-learn like api make sense"
11. "we should always be using isolated envs for reproducibility, not relying on system libraries. i.e. one requirement is to install senselab into a venv. 1. pydra itself would need to be stable and debuggable and optimized for execution. creating a PR for pydra to make these changes happen would be good. but a different ready to go layer (e.g. joblib or other workflow engine) if available could be a starting point. be critical of workflow engine capabilities. 2. in place on alpha, and core can be it's own distribution (two packages can be built from a repo, right?). 3. no such dataset exists, so this has to be done from design standpoint, not from another example. 4. yes (also principle wise, commit+push early often, ensure no identifiers leak in, and for testing do local tests and on orcd to have faster cycles, but keep load across agents in mind, and orcd partitions in mind). also from a design perspective have an agent figure out some of the scientific use cases and models that will be needed for the kinds of information senselab processes, and future extensions to actigraphy, ecg, and other such signals. in many cases certain algorithms can be applied across different timeseries, and some are going to be specific to the modality. missing licenses can be a flag that defaults to raising exception and the process could be generalized to licensing sets."
12. "how will this be tested. many tests in current senselab are overly verbose or strangely parameterized; perhaps because of how they were adjusted through iterations. some tests should just exercise logic, and some tests should exercise the limits of parameters and use cases. then there should be benchmarks as a separate evaluation with public benchmarks. regarding pydra, feel free to start a branch in pydra, but there should also be clarity of design for that. how to mix worker pools, gpu only tasks, and slurm or other engines also requires careful design. should those senselab features be in senselab only or can they be extended to pydra tasks and pydra. also regarding land in non-alpha, we can land something in pydra alpha and use it here. and for development purposes we can use uv with pointing to branches."
13. "for execution create a table of requirements and compare against popular workflow engines to convey why extending/adapting pydra is the best route for senselab"
14. "after this have a few reviewers go over all the pieces. and it's ok to open a draft pydra PR. make sure that there is a set of software coding/engineering principles being adhered to on every commit. in particular, we want to make verbosity minimal for the human and any agent. code itself should be clear to read and compact/efficient (think fastio code). profiling should detect inefficiencies at different scales. and brittleness has to be checked for always. and agents should be used to break system to set architectural standards not more brittleness."
15. "the fastio example was more about an elegant, testable, robust algorithmic efficiency instead of just writing for loops. the rest of the pieces should come from best practices in the field today for clean, robust, reusable, and efficient code"
16. "pydra core wasn't meant to be neuroimaging only. so that's not a requirement and extending it to balance both neuroimaging use cases and others is a good thing for pydra."
17. "regarding the triage workflow - there is a fair bit of brittlness through the lens of iterating on a specific set of recordings on a specific dataset. consider that triage should adopt a flywheel approach of a system that allows machines and humans to iteratively improve the system. so perhaps focus on improving senselab and then after refactor is done replace/add a flywheel system in senselab that allows datasets, pipelines, annotations, reviews, model finetuning to all happen as needed. given the complexity of this, make this a future roadmap goal that should inform not force current decisions."
18. "another principle - eliminate function redundancy and consolidation without making it brittle. there should not be multiple functions that do the "same" thing, or chunks of code copied with variants."
19. "have a software architect expert run an in depth review of the proposal with subagents"
20. "yes, senselab owns the graph format but make it compatible with pydra; run the resolution pass. also i don't see how senselab can do all the hashing. in face one of pydra's open issues is hashing functions, as many functions may be environment dependent (same function may hash differently between macos and linux). since hashing can't be used to judge distance, only exactness, should caches be invalidated when moving between machines? perhaps so, but a user may say i don't care as long as the outputs are the same/close for given inputs."
21. "why drop vllm omni? reuse default can be equivalent. 3 - sure if it makes it easier to scope and reduce context on iterations."
22. "1. accept recommendation. 2. seems brittle making assumptions. why not use agents to sharpen rather than CI through lists. perhaps some lightweight models like nimble could evaluate during CI runs."
23. "just a note that there is some work still happening in senselab, so even if a current alpha commit is frozen, we will have to look at changes made from that commit to alpha and incorporate, so some tasks should do this at somepoint."
24. "also do model selection for subagents and subagent reviewers for each task to keep moving things at a good clip and also with principles of good code (as stored in principles) in tow."
25. "perhaps one way to convey work going on during implementation is to also have a PR preview for docs which should reflect clear structure and communication of senselab for scientistists/clinicians/engineers with rich examples using public data. this should also be a design consideration for toy testing examples stored in senselab versus versioned data pulled from public resources for building the docs and not committed to the repo."
26. "make sure a state is maintained where this or future sessions can pick up from. go ahead!"

## 2026-10-31 to 2026-11-01 (implementation)

27. "make sure to monitor load and memory locally"
28. "you can remove all triage related folders from downloads. however, this task created venvs locally. the local environment should not be used for full tests" / "and models if any whether subprocess or not"
29. "also check on CI issues on github for PRs"
30. "are PRs being merged into a 2.x branch or to alpha? should be the former."
31. "update alpha for a github workflow that triggers pr doc previews for the 2.x branch, and in general any workflow updates for the 2.x work. this should be kept separate from any 1.x workflows for now."
32. On a 1.x compatibility comment carried into core: "but wasn't one of the principles no backwards compatibility?"
33. "also check other packages for 1.x compat leftovers and also look into 2.x decisions about tests and benchmarks"
34. "also was claude.md/memory.md updated for the 2.x branch to not confuse with 1.x work"
35. "simplify claude.md to be clear and specific to 2.x. is there a reason to keep 1.x stuff. it's in git history anyway"
36. "should src stay or go, or relevant files git moved and modified?"
37. "remember what i said about triage?"
38. "it seems many components deviated from original discussion and decisions. run a full review after subagent is back."
39. "i thought 22 was specifically about lists of words, not code sharpening. code review should happen during development not CI, so change it to be reviewed and compacted during development."
40. "verdict/decision seems very specific to triage"
41. "how are such things creeping in. if i did not notice it we would run into future refactors"
42. "monitor weekly limit and try to minimize token usage - be succinct and to the point in all generative processes."
43. "but the HF whisper and crisperwhisper are two different models."
44. "push and open the drafts (then merge on green CI into the enh branch)."
45. "models often use different data type on different systems and are not guaranteed to be bitwise identical. provenance should capture the difference. given that we may want to optimize a pipeline in a cluster, a user should be able to use what's available but if the user's requirement is consistency then that should enforce differences across versions. some models/tools will behave identically, and some not. without knowing, environments with different versions should be treated as different software agents."
46. "confirm on licenses. noting that licensing should be transparent and whether it can be used should be determined by user."
47. "there will be many vllm server paths or vllm-omni server paths. if it's a task that can be reused keep it. or a pipeline that can be reused."
48. "R-186 - we should not be determining whether two things are equivalent beyond standard numpy metrics (exact, equal within some tolerance, etc) and hashing . definitely know config settings to set thresholds or numbers. won't output hashes change if outputs change, and then we need to know what in the output changed, and that's an entity specific hashing requirement."
49. "also tolerances can be evaluated through benchmarks in the future."
50. "ask a subagent to investigate why any pydra job takes 20 mins to run. the principles associated with senselab refactor should generally apply to pydra as well."
51. "open separate pydra-pr - ask the subagent to optimize that by also looking at action history and artifact caching (e.g. containers - also the slurm container could be woefully out of date). macos runs are typically much slower. and perhaps when a pr is marked for release it could enable a broader suite of tests."
52. "i'm still worried 902 is changing the intent of tests as a workflow system that could be running on multiple nodes with many parallel processes. also not clear where slurm.tar is coming from. it seems that pr should run full tests before being merged into main. do b - regarding cache invalidation, we don't need the next release to be compatible with prior caches. pydra is still alpha, so changes could break things."
53. "the whole point of pydra is cf or parallel, why is serial (which uses a very different pattern) being used"
54. "we should also optimize the matrix of python so that 3.13 becomes default and the rest 3.11 - 3.15 run when merging a release tagged PR."
55. "senselab should single python default to the google colab default python (it is provided in their release notes)"
56. "all PRs should get fast tier automatically to any branch." (pydra CI: `pull_request` on every base; full tier required only into `main`.)
57. "paths can be scrubbed. add to a principle to separately create a gitignored file that can contain references, but anything that can be merged into a commit (such as a spec) should not contain path or content of file references." (P-28 amended 2026-11-03.)
58. "regarding atomicity, isn't a mkdir inside a cache directory atomic across filesystems? and couldn't two directories be sufficient to maintain a heartbeat with mkdir + rmdir?" — "yes, amend" (ADR-003 amended 2026-11-03).
59. "the heartbeat setting should be in pydra, right?" (P3-53: pydra owns the job-lease heartbeat; senselab configures it.)
60. "let's review the intent of hashing in pydra, and the circumstances under which a function hash should change. ... hashing is intended to say no need to rerun this because the steps/algorithm underneath this function did not change. a comment change is not a code change. a user may or may not care if scipy/numpy version has changed depending on how strict they want to be about reproducibility." Decided after a principal review: adopt its design (code part of the key by `code_hash` tier `function`/`module`/`user`, default `user`, user code inferred from install paths with an override; environment, interpreter and package versions recorded and compared by `reuse`, default `consistent`; `version=` replaces the code part only; PR #906 trimmed to closure hashing; four follow-up PRs).

## 2026-12-12 (Phase 4 scope)

Owner decision 33, in plain wording (the plan's decision numbering, `plans/phase-4.md`):

- Phase 4 brings only general, non-duplicate tasks that are relevant.
- audio_analysis is the older, poorly constructed workflow and is not migrated to 2.x. Its reusable tasks for audio
  and speech analysis are kept: they become Phase 5 tasks; the rest is not migrated.
- Triage is rebuilt later off the triage stack being updated to separate dataset config, not ported from the pinned
  stack SHA. The provisional mark and its reference branch are retired.
- Video is deferred, to be revisited later; focus on audio for now.
- The classification, enhancement, diarization and ASR backends of Tasks 16-19 stay in Phase 4 as general backends.
  Task 19 adds two child-speech models: `drivendata/pasketti-word` (a Qwen3-ASR fine-tune run through `qwen_asr` with
  vLLM) and `drivendata/pasketti-phonetic` (WavLM-Large CTC for IPA phones and word boundaries on 20 ms frames, run in
  fp32), both under `bigcode-openrail-m`.
- Word consensus, loudness and SQUIM speech quality move to Phase 5 as general tasks.
- The P-12 exit runs on the public fixture and the synthetic cohort only, without B2AI. Task protocols, lexicons and
  cohort land with their first reader.

## 2026-12-13 (Phase 4 Task 9)

Owner decision 34, in plain wording (the plan's decision numbering, `plans/phase-4.md`): "instead of thinking as proper
bids, it should treat it as some structured representation. a proper bids adapter would use bids schema tools. that can
be a future enhancement. the voice dataset is bids-like."

- The dataset adapter is a structured, BIDS-like layout adapter, not a BIDS validator. The dataset profile declares the
  layout (entity keys and directory levels, sidecar mapping, views); the adapter reads files as declared and enforces no
  BIDS rule the profile does not state. Its public names claim no BIDS conformance (`layout_dataset`, `Dataset.layout`,
  the ignored reason `outside-layout`); the BIDS-like layout stays the default, since the voice dataset uses one.
- A proper BIDS adapter built on the BIDS schema tools is a Phase 5 item.

## 2026-12-26 (face identity, embeddings and provenance)

- On whether a task should be able to ask how its input was made (#850): "shouldn't a talk carry it's full provenance and
  that input can be asked for it? in pydra, provenance is stored separately, but the task output cache location contains
  task configuration inputs. but what if there was a node in between. so it's not just cache key it's real provenance."
  And on what a reused result's history names: "provenance should be accurate".
- On a privacy rule for face identity: "isn't it similar to speaker embedding". Then, following the same children across
  videos being scientifically useful: "ok with treating any embeddings in a shared rule".
- On ports that break a user scenario: they may merge when the gap is stated in the task's limits and tracked by an
  MVP-blocking issue.

## 2026-12-26 (use cases, release order and benchmarks)

- The use cases that drive the plan: audio recordings from an experimental session (triage), video conversations between
  individuals, health metrics from audio, video and text, event detection and causal modelling, knowing which ages and
  conditions a model is good for, new kinds of analysis, and bringing in new models and toolkits. Also continuity for
  1.x users: "don't bring something to them that's not useful or makes them want to continue to use 1.x"; "the simplest
  thing is to bring tasks over". And what a toolkit for an agent should have built in and qualified.
- On the order, naming triage, the analysis of home videos and conversational analysis as the important ones: "all should
  be supported in the sense that any core task that pipeline used should be in 2.x, any reusable targeted pipeline built
  using the tasks can be the next step, and full blown pipelines that reuse tasks and other pipelines can be b1." And:
  "not all pipelines are in 1.x", so the tasks are read from the pipelines in use, not from 1.x alone.
- On deciding whether a task belongs: "perhaps ask the question could the pipeline benefit from a task being included
  (for comparison, etc)". So a task or backend counts when a pipeline would gain from it, not only when one calls it.
- On a record per model of the ages, conditions and languages it was tested on, its accuracy and its cost: it "will
  require a lot of benchmarking and extra work that's likely to change. instead for now it should simply have a docs page
  that points to benchmarks that exist rather than running it."
- An early test build, `2.0.0.dev1`, "is reasonable". The tag itself is still asked for when it is ready.
- On what senselab is for: "over time the goal of senselab is to provide useful tools, not just all tools available.
  however, there is significant uncertainty around how well a tool does what it says it does. we already went through a
  significant iteration for even just fundamental frequency estimation, and knowing that tools work differently for
  different recording conditions (from lab to in the wild), a focus for now is to make it easy to bring in an evaluate
  tools." So bringing in and evaluating tools comes before porting more of them.
- On the open 1.x feature PRs: each is closed, unmerged, once its 2.x version is in.
- On extra models and the order of evaluation: "yes, use the light path for extra models and put an evaluation pathway
  before MVP that can test robustness (that it runs), and end-to-end pipeline builds will optimize as appropriate". So
  before the first release each tool is shown to run on varied recordings; how well it does, and tuning, come with the
  pipelines that use it. Extra models do not block the first release.
- On recorded video calls: "a zoom video is effectively two cameras but not at the same place observing the same objects",
  "two or more". So each tile is a view of its own: measured by itself, with its own direction toward the camera; positions
  are not compared between views, and a view is not a person (#951). Several cameras in one room are the opposite case.
- On calls that switch between cameras: "for my zoom use case it's side by side, but any pipeline should consider
  switches including switches that are not because of speaker's voice but microphone picking up something", though call
  systems do this less than they did. So side by side comes first, and a switch is never taken as proof of who speaks.
- On `video.localize_events` after its test (#883): "keep the tool as it is the baseline comparison" for a study of home
  videos, and "also we need to do that with qwen-omni in harnessed mode with tools. that hasn't been implemented". So the
  task ships, marked experimental and not for event times, and stays unchanged as the baseline; the harnessed mode, in
  which the model moves through the video with tools, is built and compared with it on the same videos (#964, #966).
- On the model for the harnessed mode's trial (#982): "use muse glimmer 1.5". It sees pictures and calls tools but takes
  no sound. The baseline stays on Qwen3-Omni, so the trial also runs Muse Glimmer 1.5 without tools, to tell the effect
  of the model from the effect of the tools.

## 2026-12-27

- On the trial of #982: "sure" to adding Muse Glimmer 1.5 in fixed windows as a second way to find events (#988) and to
  pausing the mode with tools until long recordings with labeled events are there. The baseline does not change.
- On usage reports: "yes" to a pull request for 1.x that turns them off by default. It is not merged without the owner,
  since a merge there makes a release.
- On rare faults (#1035): "this seems like a corner case and rare, shouldn't an mvp park this through detection and follow
  up if priorities require that, rather than resolve it (more generally shouldn't this be a rule everywhere)". So for the
  first release a fault is judged by how likely it is in the driving use cases and whether it is silent. Common: fixed.
  Rare and silent: the smallest check that refuses or warns and says what to do; the rest is an issue after the release.
  Rare and visible: an issue. #1035 becomes a refusal; #1029, #1033 and #1034 are parked.
- On licenses (#758): "it depends on the user. so add unknown to the refuse alongside non-commercial, and let the user
  override it. senselab can still wrap and distribute them for now."
- On the public roadmap (#787): "you should always do that so some other agent can take over". So the roadmap and its
  handover comment (State, Next steps, Open questions, Links) are updated after each merge, without asking.
- On #989, usage reports in 1.x off by default: "yes" to the merge into `alpha`. Merged on this day.
- On the sorted list of 33 faults: "yes" to applying it. Nine move to after the first release (#838, #845, #853, #858,
  #863, #869, #878, #881, #916); fourteen get the smallest check (scope written on each issue); ten are fixed. Moving
  #863 changes the earlier line that 2.x must not be slower than 1.x, for very short texts.
- On a proposal to move 17 tools to after the first release: "the b2aiprep pipeline uses a lot of those, so b2ai releases
  would break"; the analysis of home videos uses movement measures and SAM 3; verdicts, many quality measures and
  transcript accuracy are part of triage. The proposal is withdrawn. The projects that build on senselab are searched
  before a tool is called unused, and what they use comes first.
- On stored sound (2026-12-28): "senselab should always use FLAC to ensure space is optimized". So every sound that
  senselab writes, for the user or into its store, is FLAC; uncompressed arrays and WAV are not used for it.
- On what provenance tracks (2026-12-28): "keep it at inputs and outputs not what is done inside (except for noting that
  in provenance activity)". So the graph links whole inputs to whole outputs. A tool that joins or mixes recordings
  notes on its activity how it did so; no link says which channel or stretch of an output came from which input.
- On what a tool does (2026-12-28), about `face="largest"` and what senselab reads before a run: senselab is a toolbox.
  "it seems senselab is doing a lot of interpretation in both these streams, and that should be left to higher level
  pipelines as appropriate". So a tool measures and returns what it found, with the model's scores; choosing (which
  face, which person, what is good enough) is a step of a pipeline. Following a person and then taking features of
  that person is the way for video, not one face picked in each frame.
  Added the same day: "pipelines don't need to interpret, but certain pipelines can have rules". So a pipeline may simply
  return what its tools measured; one that chooses or judges does it by rules it states.
  And: "a robust pipeline does the right thing for a user. right thing can be opinionated but made clear".
- On refusing recordings a model does not take, before a run (2026-12-28): "this should then be a consistency check task
  rather than senselab doing it". So the runner does not look at channels and rate. A tool refuses what its model does
  not take. Refined the same day: "a check task is too vague, it needs to be intentional. for example resample is an
  intentional task that may conform everything to a common rate". So there is no general check task: a step has a
  purpose of its own, such as bringing all recordings to one rate.
- On provenance (2026-12-28): "pydra has a message layer that encodes provenance - why not reuse it or make sure that's a
  core pydra feature that provnance can get passed alongside inputs". So the link from an input to the result it came
  from belongs in pydra, and senselab keeps its own terms and the export. The four layers (data types, tools,
  pipelines, engine) are in the README of the code branch; the changes to make before the release were agreed with it.
- On what a tool and a pipeline are (2026-12-28): "tools do what tools do. a wrapped tool can be an entire complex pipeline
  that someone created. effectively a tool or pipeline is simply y = f(x) where y and x can be multiples (and pydra's
  framework already has those abstractions)". So they are one kind of thing, not two layers. This replaces the four
  layers above: there are data types, functions (tools and pipelines) and the engine.
- On triage (2026-12-28): "we can start using it in building the triage pipeline", from tools that exist, "without recreating
  new tools"; "generating a consensus transcript should be a tool that exists"; functions that do not exist yet are
  marked as not implemented. "there are also pipelines inside the triage pipeline that would be useful tools, so having a
  pipeline be a tool is also something [to] address". So the useful parts of a pipeline are packaged by themselves, and a
  packaged pipeline is used just as a tool.
- On senselab's `Pipeline` as a layer over pydra's workflow (2026-12-28): "any reason why the p object isn't just a wrapper
  around pydra's?"; the dataset adapter "is a good senselab component for now"; a pipeline that is a tool "should also be
  callable". On doing it after the first release: "if we release it fixes our api, not a good thing to change after
  release". So the public API of pipelines is settled, and this change made, before 2.0.0a1 (#1117, #1124).
- On identity in that layer (2026-12-28): "senselab can continue to inject checksum identity as it does now - pydra's new
  checksumming mode allows for various possibilities. senselab already has a notion of versioning a task in it". So
  `CallIdentity` stays the keyed input of every tool, with the task's declared version.
