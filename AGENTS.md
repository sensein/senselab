# AGENTS.md

This branch is senselab 2.x: the packages under `packages/`. The 1.x tree under `src/` is frozen and not
developed here.

Read [CLAUDE.md](CLAUDE.md) before working; it and [README.md](README.md) hold the setup, the test and lint
commands, and the conventions.

Agents that build follow the lab's [implementer](https://github.com/sensein/agent_skills/blob/main/agents/implementer.md) rules, and agents that review its
[reviewer](https://github.com/sensein/agent_skills/blob/main/agents/reviewer.md) rules, which its plugin installs as agents. senselab adds "Agents and model selection" in
[engineering.md](specs/20261030-140022-senselab-2x-api/engineering.md), the principles and checklist there, and the
brief each agent is given, in `scripts/data/briefs/`. Where they differ, senselab's rule holds.
`.claude/agents/senselab-architect.md` reviews a design as a whole.

Never run `pytest -n auto`. Run the tests of the package or directory you changed, serially.
