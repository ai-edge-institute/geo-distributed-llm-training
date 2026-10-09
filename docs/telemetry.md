# Telemetry (contract v2)

What the clients and the parameter server write to InfluxDB with `--enable_stats_upload`, and how to
point a run at the dashboards. Introduced in refactor phase P5 (issue #14). The dashboards that read it
are `backbone-demo` and `backbone-ops` of the visualisation repository (`aiedge_e2e_visualization`,
generator `dashboards/generate_10_backbone.py`, contract page `docs/data-contract-backbone.md`, which
mirrors the tables below).

Code: `client/utils/telemetry.py` (`TelemetryExporter` for the clients, `PSTelemetryExporter` and
`PSRoundStats` for the parameter servers, `InfluxWriter`). `client/utils/metric_utils.py` keeps the old
name `FluxdbExporter` as an alias of the client exporter.

## Switching it on

| | client | parameter server |
|---|---|---|
| flag | `--enable_stats_upload` | `--enable_stats_upload` (pretraining and finetuning PS) |
| run tag | the run name: `--run_name`, else the YAML `run_name`, else the config stem | `--run_name` (use the clients' run name), else `$GDLT_RUN_NAME`, else `ps-<port>` |
| site tag | `$GDLT_SITE`, default the short hostname | same |
| rank tag | `--stats_upload_rank`, default `--rpc_worker_rank` | `ps` |
| connection | `VIS_INFLUX_URL`, `VIS_INFLUX_ORG`, `VIS_INFLUX_TOKEN`, `VIS_INFLUX_BUCKET` | same |

All clients and the PS of one run must use the same run tag; a run whose clients have different YAML
`run_name`s (e.g. `openwebtext_{0,1,2}_fedavg.yaml`) needs `--run_name <tag>` on every client. Without
the four `VIS_INFLUX_*` variables the exporter logs one warning and drops every point; training is not
affected. Real runs write to `gdlt_backbone`; `gdlt_backbone_synth` holds synthetic data only (the
dashboards' synthetic writer refuses any other bucket, and the harness' `influx_tool.py env` refuses
`*_synth`). Run tags starting with `smoke` or `localtest` are hidden by the dashboards' run picker.

Without `--enable_stats_upload` nothing of this runs (no exporter, no writer thread); the training is
bit-identical to the code without telemetry (Q1-Q4, Q8, Q9 of `docs/validation.md`).

## Shape

| Item | Value |
|---|---|
| bucket | `$VIS_INFLUX_BUCKET` (real runs `gdlt_backbone`) |
| measurement | `backbone` |
| field | `value` (float; counters too) |
| metric name | tag `type` |
| tags on every point | `run`, `site`, `rank` (client rank or `ps`), `role` (`client` \| `ps`), `task` (`pretrain` \| `finetune`), `method` (`none` \| `lora` \| `ravan` \| `hybrid_lora`), `type` |
| timestamps | the writer's wall clock (ns). All points of one client report share one timestamp; all points of one PS round share one timestamp. |

## Client types (`role=client`)

Reports: *report* = every logged iteration (`log_interval`; master process); *sync* = the report written
once per sync round, after the update is loaded; *eval* = the report written after an evaluation; *poll*
= the GPU utilisation thread (every second, every process of the client; its points carry the client's
rank). A sync or eval report also carries every *report* type.

| type | unit | cadence | meaning |
|---|---|---|---|
| `epoch_tot` | count | report | epochs configured |
| `epoch_curr` | count | report | current epoch |
| `step_tot` | count | report | steps per epoch |
| `step_curr` | count | report | current iteration |
| `lr_curr` | 1 | report | learning rate |
| `loss_train` | nats | report | training loss of the logged iteration |
| `mem_curr`, `mem_peak`, `mem_resv`, `mem_resv_max` | MB | report | CUDA memory allocated, peak allocated, reserved, max reserved |
| `data_sent_tot`, `data_received_tot` | MB (MiB), cumulative | report | bytes sent to / received from the PS, initial model included |
| `loss_eval` | nats | eval | evaluation loss |
| `eval_f1`, `eval_em` | % (0-100) | eval | question-answering finetuning: token F1, exact match |
| `gpu_util` | % | poll | GPU utilisation |
| `rtt_latest_ms`, `rtt_avg_ms` | ms | sync | upload start -> update received; running mean |
| `compute_time` | s | sync | local training since the end of the previous round (first round: since the training loop started) |
| `up_time` | s | sync | payload build + encoding + upload |
| `wait_time` | s | sync | upload done -> first byte of the update (barrier and aggregation) |
| `down_time` | s | sync | first byte of the update -> update decoded, acknowledged and loaded |
| `bytes_up`, `bytes_down` | bytes, cumulative | sync | `data_sent_tot`, `data_received_tot` in bytes |
| `comp_ratio`, `comp_payload_sz` (MB), `comp_time_quant` (s), `comp_time_encode` (s, -1 without Huffman), `comp_overhead_pct` (%), `skew_factor` (-1 without Huffman) | | sync | payload compression of the last upload; only with `--payload_compression` on |
| `idle_latest_ms`, `idle_avg_ms` | ms | sync | hybrid LoRA only: idle time before the update arrived (= `wait_time`), running mean |
| `big_steps_latest`, `big_steps_all` | count | sync | hybrid LoRA only: big steps of the round, since the start |

`compute_time + up_time + wait_time + down_time` is the period of a sync round. The timing marks come
from `ParameterClient.last_timing` (`send_start`, `send_end`, `first_chunk`, `recv_end`).

## Parameter-server types (`role=ps`, `rank=ps`)

One point per type per round, written when every client has acknowledged the round's parameters.

| type | unit | meaning |
|---|---|---|
| `round` | count | rounds completed by this PS (1, 2, ...) |
| `aggregated_workers` | count | client updates merged in the round (outdated ones excluded) |
| `bytes_in` | bytes | updates received for the round |
| `bytes_out` | bytes | parameters sent in the round (all clients) |
| `allreduce_ms` | ms | all-reduce between parameter servers in the round (0 without one) |
| `comp_ratio` | 0-1 | compression on: received payload / raw tensor bytes of the updates |

Several parameter servers of one run write the same series unless each gets its own `GDLT_SITE`.

## Writer

`InfluxWriter` queues line protocol and posts it from a daemon thread to `/api/v2/write` (gzip, every
second or 1000 lines). A failed post is retried five times with back-off (1, 2, 4, 8 s); a batch refused
with a 4xx other than 429 is dropped at once. Dropped points are logged as warnings, never raised.
`close()` (end of training; PS shutdown) flushes the queue with a 30 s bound.

## Contract v1 (legacy)

`VIS_LEGACY_MEASUREMENT=1` also writes every client report in the v1 layout read by the hand-made
dashboards: measurement `pretraining` / `finetuning` (the task's `measurement`), tags `type` and
`client="Worker <rank>"`, v1 type names (`f1_val`, `em_val` for `eval_f1`, `eval_em`; the v2-only types
are not written). Differences from the v1 exporter: `loss_eval` is written only after an evaluation (v1
repeated the last value, 0.0 before the first evaluation, in every report); the round-trip and
compression types only in the sync report; the per-iteration report only on logged iterations (v1
reported every iteration with the last logged loss and failed on iteration 0 when `log_interval` > 1).

## Checking a run

```
scripts/dev/equiv/influx_tool.py count --start <ISO> --stop <ISO> --run <tag>       # points per type|role:rank, tags
scripts/dev/equiv/checks.py telemetry <harness run dir> --clients N [--require ...]  # the contract check of Q5/Q5c/E6
make -C <viz repo> check PROJECT=backbone PROFILE=demo|ops RUN=<tag> FROM=<ISO> TO=<ISO>
```
The harness scenarios Q5, Q5c and E6 (`docs/validation.md`) run the contract check; their settings
(`GDLT_INFLUX_BUCKET`, `GDLT_RUN_TAG`, `GDLT_SITES`) are described in `scripts/dev/equiv/scenarios/_telemetry.sh`.
