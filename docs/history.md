# History

The code grew from 2024 on many branches of one repository, one per experiment. The release tags of the 2025
experiments are `pretraining_y2025_v1.0`, `ravan_y2025_v1.0`, `hybrid_lora_y2025_v1.0` and
`compression_y2025_v1.0`. The repository was consolidated in 2026 (issues #1, #2 and #9 to #16): the pretraining
branch became the modular `main`, the pretraining feature branches (`vis-main`, `CommOpt-multi-ps`,
`vis-main-compression`) and the finetuning branches (`vis-ravan`, `vis-hybrid-lora` and their predecessors) were
merged with every original commit kept in the history. Branches that were not merged are preserved as
`archive/<branch>` tags; the pre-consolidation `main` is the tag `pre-refactor-main`.

## The refactor stage (October 2026)

The rules came from RFC issue #2. Every contributor's commits stay in the history: a branch close to `main` was
merged with `git merge --no-ff`; a branch that had diverged too far was recorded with an ancestry merge and its
logic ported in small commits that name the source commits and carry `Co-authored-by` trailers of their authors.
Every pull request kept the default behaviour unchanged, and showed it: the equivalence harness
(`scripts/dev/equiv/`, [`validation.md`](validation.md)) was built first (phase P0), its goldens were recorded at
`baseline-harness` (`pre-refactor-main` plus a seed overlay), and every intended behaviour change was declared in
its pull request and got a new golden.

The phases ran from 2026-10-08 to 2026-10-10. P1 made `main` modular: seed and determinism flags, run directories,
`client/train.py` split into the entry point, the sync manager and the tasks, the multi-PS functions in
`server/multi_ps.py`, the YAML key `task_type` (tag `phase1-done`). P2 absorbed the pretraining feature branches
behind flags whose defaults keep the P1 behaviour (`phase2-done`). P3 consolidated the finetuning branches on the
RAVAN lineage and fitted them to the `BaseTask` interface; P4 merged them into `main` and ran the cross-paradigm
matrix (`refactor-merged`). P5 introduced the telemetry contract v2 (`phase5-done`); P6 tagged and deleted the
retired branches, wrote the documentation and the CPU CI, and passed the release gate (`phase6-done`,
`refactor-stage-done`). The gates and their goldens are recorded in [`validation.md`](validation.md).

After the stage, P7 aligned the code with the position paper (issues #36 to #40, tag `p7-done`, 2026-10-21):
resume restores the iteration and the data position, `data_shard: client` gives every client its own shard,
telemetry contract v2.1, the paper's terms with `--sync_steps` and `--sync_seconds`, and the parameter server's
`--round_timeout`; P7.11 to P7.13 cleaned up the protocol comments, dead code, duplicate launchers and the harness
scenarios. A deep test of `main` on 2026-10-25 (a static audit and behaviour probes on GPUs) made 59 findings; the
fixes (issues #54 to #64) added protocol version 2 with client sessions and the acknowledgement timeout, RPC
deadlines and `--ps_reconnect`, start-up validation, resume under FSDP, cheaper payload compression, launchers that
start as documented, and this documentation.
