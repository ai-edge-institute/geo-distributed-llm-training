# Q1c @ . (0f41ac54ed)

- result: **PASS**
- profile cpu, tier Q, seed 4096, cards none, budget 480 s
- start 2026-10-21T11:02:12Z, driver 2026-10-21T11:02:12Z -> 2026-10-21T11:02:56Z
- exit codes: {"client0": 0, "ps0": 143}
- note: CI variant of Q1c: CPU only, 2 threads, AVX2 code paths pinned (scripts/ci/scenarios/Q1c.sh)

| client | inc | steps | first iter | last iter | last loss | evals | syncs (iter:version) | ckpts |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 59 | 0 | 58 | 10.2719 | 6 | 19:1 39:2 59:None | 6 |

| PS | rounds | workers per round | big steps per round | modes | restored sends | outdated |
|---|---|---|---|---|---|---|
| 0 | 3 | [1, 1, 1] | [5, 5, 5] | ['local'] | 0 | 0 |

Files: meta.json, logs/, trace/, state/ (checkpoints + state_stats.json)
