# Telemetry (contract v2.1)

What the clients and the parameter server write to InfluxDB with `--enable_stats_upload`, and how to
point a run at the dashboards. Introduced in refactor phase P5 (issue #14), revised to v2.1 in P7.3
(issue #38; see "Changes in v2.1" below). The dashboards that read it are `backbone-demo` and
`backbone-ops` of the visualisation repository (`aiedge_e2e_visualization`, generator
`dashboards/generate_10_backbone.py`, contract page `docs/data-contract-backbone.md`, which mirrors the
tables below). Follow-up outside this repository: that contract page and the `backbone-*` dashboards still
describe v2 and need the same bump (the `gpu` tag of `gpu_util`, the per-event report contents, the
`comp_ratio` denominator).

Code: `client/utils/telemetry.py` (`TelemetryExporter` for the clients, `PSTelemetryExporter` and
`PSRoundStats` for the parameter servers, `InfluxWriter`).

## Switching it on

| | client | parameter server |
|---|---|---|
| flag | `--enable_stats_upload` | `--enable_stats_upload` (pretraining and finetuning PS) |
| run tag | the base run name: `--run_name`, else the YAML `run_name`, else the config stem; never `--run_name_suffix` | `--run_name` (use the clients' run tag), else `$GDLT_RUN_NAME`, else `ps-<port>` |
| site tag | `$GDLT_SITE`, default the short hostname | same |
| rank tag | `--stats_upload_rank`, default `--rpc_worker_rank` | `ps` |
| connection | `GDLT_INFLUX_URL`, `GDLT_INFLUX_ORG`, `GDLT_INFLUX_TOKEN`, `GDLT_INFLUX_BUCKET` | same |

All clients and the PS of one run must use the same run tag. `--run_name_suffix` names only the run
directory (`<base>_<suffix>`), so several clients started from one YAML (for example on one machine) share
one dashboard run and keep separate directories. A run whose clients have different YAML `run_name`s (e.g.
`openwebtext_{0,1,2}_fedavg.yaml`) needs `--run_name <tag>` on every client.

Connection: each `GDLT_INFLUX_*` variable falls back to the older `VIS_INFLUX_*` name when it is empty; the
exporter then logs one notice naming the old variables it used. Without a URL, org, token or bucket
`--enable_stats_upload` is refused at start-up, by the client and by the PS, with one line naming the missing
variables (it used to log one warning and drop every point). Real runs write to
`gdlt_backbone` (the default of the Makefile, `sites.env.example`, `scripts/finetune/sites/.env.example` and
`docker-compose.yml`); `gdlt_backbone_synth` holds synthetic data only (the dashboards' synthetic writer
refuses any other bucket, and the harness' `influx_tool.py env` refuses `*_synth`). Run tags starting with
`smoke` or `localtest` are hidden by the dashboards' run picker.

### Launchers

| launcher | telemetry |
|---|---|
| `scripts/ps/run_ps.sh`, `scripts/ps/run_ps_fedavg.sh`, `scripts/pretrain/sites/run_ps{0,1}.sh`, `make start_ps` | `--enable_stats_upload` when `GDLT_INFLUX_URL` (or `VIS_INFLUX_URL`) is set, `--run_name "$GDLT_RUN_NAME"` whenever that is set; `GDLT_RUN_NAME` without a URL prints `telemetry off: GDLT_INFLUX_URL is not set` on stderr and the PS starts without telemetry (the PS refuses `--enable_stats_upload` without the settings); `run_ps{0,1}.sh` default `GDLT_SITE` to `ps0` / `ps1` |
| `scripts/pretrain/sites/run_{osu,utaustin,wisc}.sh`, `scripts/pretrain/run_llama_{osu,utaustin}.sh`, `make start_client_*` | `--enable_stats_upload` when `GDLT_INFLUX_URL` (or `VIS_INFLUX_URL`) is set, plus `--run_name "$GDLT_RUN_NAME"` when that is set; `GDLT_SITE` defaults to the site name |
| `scripts/finetune/sites/run_<site>.sh` | as above; the YAML `run_name` becomes `$GDLT_RUN_NAME` when set, the run directory gets `--run_name_suffix site_<SITE>`; `GDLT_SITE` = the lower-case site name |
| `scripts/finetune/sites/test_local.sh` | PS and clients share `GDLT_RUN_NAME` (default `hybrid_demo`); client directories `<run>_client<r>` |

Set `GDLT_RUN_NAME` to the same value at every site of a run (`sites.env`, `scripts/finetune/sites/.env`).

### Local stack (`docker-compose.yml`)

`docker compose up -d influxdb grafana` starts InfluxDB 2.7 (port 8086) and Grafana 12 (port 3000). One-time
setup: export `GDLT_INFLUX_TOKEN` (any long random string) before the first start; InfluxDB then creates the
org `GDLT_INFLUX_ORG` (default `aiedge`), the bucket `GDLT_INFLUX_BUCKET` (default `gdlt_backbone`) and an
admin token with that value (`DOCKER_INFLUXDB_INIT_*`; later starts reuse the `influxdb-data` volume and
ignore these settings). Point the runs at it with `GDLT_INFLUX_URL=http://<host>:8086` and the same org,
bucket and token, and add an InfluxDB data source (query language Flux, URL `http://influxdb:8086`) in
Grafana. The compose file's `client` and `parameter-server` services are wired to the same variables.

Without `--enable_stats_upload` nothing of this runs (no exporter, no writer thread); the training is
bit-identical to the code without telemetry (Q1-Q4, Q8, Q9 of `docs/validation.md`).

## Shape

| Item | Value |
|---|---|
| bucket | `$GDLT_INFLUX_BUCKET` (real runs `gdlt_backbone`) |
| measurement | `backbone` |
| field | `value` (float; counters too) |
| metric name | tag `type` |
| tags on every point | `run`, `site`, `rank` (client rank or `ps`), `role` (`client` \| `ps`), `task` (`pretrain` \| `finetune`), `method` (`none` \| `lora` \| `ravan` \| `hybrid_lora`), `type` |
| extra tag | `gpu` on `gpu_util` points only: the local rank of the process that polled the GPU (0 without torchrun) |
| timestamps | the writer's wall clock (ns). All points of one client report share one timestamp; all points of one PS round share one timestamp. |

## Client types (`role=client`)

Reports: *step* = every logged iteration (`log_interval`; master process); *sync* = the report written
once per sync round, after the update is loaded; *eval* = the report written after an evaluation; *poll*
= the GPU utilisation thread (every second, every process of the client; its points carry the client's
rank and the process' local rank as `gpu`). Each report carries only what its event measured:

| report | types |
|---|---|
| step | `epoch_curr`, `step_curr`, `epoch_tot`, `step_tot`, `lr_curr`, `loss_train`, `mem_curr`, `mem_peak`, `mem_resv`, `mem_resv_max` |
| eval | `epoch_curr`, `step_curr`, `loss_eval`, `eval_f1`, `eval_em` (the last two for question answering only) |
| sync | `epoch_curr`, `step_curr`, `data_received_tot`, `data_sent_tot`, `rtt_latest_ms`, `rtt_avg_ms`, `compute_time`, `up_time`, `wait_time`, `down_time`, `bytes_up`, `bytes_down`; the compression types with `--payload_compression`; the hybrid-LoRA types with hybrid LoRA |
| poll | `gpu_util` |

`epoch_curr` and `step_curr` are in every report so that its points can be aligned by timestamp.

| type | unit | cadence | meaning |
|---|---|---|---|
| `epoch_tot` | count | step | epochs configured |
| `epoch_curr` | count | all | current epoch |
| `step_tot` | count | step | optimizer (big) steps per epoch: `len(train_loader) // gradient_accumulation_steps`, where `len(train_loader)` is the number of batches (iterations) of one epoch of this client (of this FSDP rank's shard) |
| `step_curr` | count | all | current iteration (counts batches, not optimizer steps; equal units when `gradient_accumulation_steps` is 1) |
| `lr_curr` | 1 | step | learning rate |
| `loss_train` | nats | step | training loss of the logged iteration |
| `mem_curr`, `mem_peak`, `mem_resv`, `mem_resv_max` | MB | step | CUDA memory allocated, peak allocated, reserved, max reserved |
| `data_sent_tot`, `data_received_tot` | MB (MiB), cumulative | sync | bytes sent to / received from the PS, initial model included |
| `loss_eval` | nats | eval | evaluation loss |
| `eval_f1`, `eval_em` | % (0-100) | eval | question-answering finetuning: token F1, exact match |
| `gpu_util` | % | poll | GPU utilisation |
| `rtt_latest_ms`, `rtt_avg_ms` | ms | sync | upload start -> update received; running mean |
| `compute_time` | s | sync | local training since the end of the previous round (first round: since the training loop started) |
| `up_time` | s | sync | payload build + encoding + upload |
| `wait_time` | s | sync | upload done -> first byte of the update (barrier and aggregation) |
| `down_time` | s | sync | first byte of the update -> update decoded, acknowledged and loaded |
| `bytes_up`, `bytes_down` | bytes, cumulative | sync | `data_sent_tot`, `data_received_tot` in bytes |
| `comp_ratio`, `comp_payload_sz` (MB), `comp_time_quant` (s), `comp_time_encode` (s, -1 without Huffman), `comp_overhead_pct` (%), `skew_factor` (-1 without Huffman) | | sync | payload compression of the last upload; only with `--payload_compression` on. `comp_ratio` = compressed payload bytes / raw tensor bytes (`numel * element_size` of the uploaded tensors at the wire dtype); below 1, its inverse is the compression factor; `comp_payload_sz` is the compressed size |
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
| `comp_ratio` | 0-1 | compression on: received payload / raw tensor bytes (`numel * element_size` at the wire dtype) of the round's updates; the same definition as the client's `comp_ratio` |
| `stale_updates` | count | client updates of the round discarded because they were based on an older model version (issue #40); written when the PS runs with `--round_timeout`, or when the round discarded at least one update |
| `dropped_workers` | count | clients dropped because they did not acknowledge within `--ack_timeout` (issue #54); written with the round in which it happened (or the next one), when not zero |

Several parameter servers of one run write the same series unless each gets its own `GDLT_SITE`.

## Writer

`InfluxWriter` queues line protocol and posts it from a daemon thread to `/api/v2/write` (gzip, every
second or 1000 lines, `REQUEST_TIMEOUT` = 10 s per request). A failed post is retried five times with back-off
(1, 2, 4, 8 s); a batch refused with a 4xx other than 429 is dropped at once. Failures are logged as warnings,
never raised: the first failed write at once, with the URL and the error (`Telemetry: cannot write to InfluxDB
<url> (<error>) ...`), a continuing failure at most once a minute (`FAILURE_REPORT_EVERY`) with the points dropped
so far, a recovery once. Training is not slowed down by a database that is down, refuses the token or does not
answer. `close()` (end of training, a failing client's exit, PS shutdown) flushes the queue with one attempt per
batch and waits at most `CLOSE_TIMEOUT` = 5 s (`client/utils/telemetry.py`; it was 30 s, so an unreachable database
delayed every exit by 30 s); with failures it logs one summary line (points written, dropped, not sent).

## Changes in v2.1 (P7.3, issue #38)

Addition (issue #54): the PS type `dropped_workers`. Nothing was renamed.

- Connection variables `GDLT_INFLUX_*` (the `VIS_INFLUX_*` names still work as a fallback, with a notice).
- `gpu_util` points carry the tag `gpu` (local rank): the processes of one FSDP client no longer interleave
  in one series.
- Event-specific reports: the eval and sync reports no longer resend `loss_train`, `lr_curr`, the memory
  types, `epoch_tot` and `step_tot` of the last step report; `data_*_tot` moved to the sync report (they
  change only there).
- `step_tot` is the number of optimizer steps per epoch (v2 divided the batch count by the batch size once
  more).
- `comp_ratio` on the client uses the raw tensor bytes as denominator, like the PS (v2 used the size of a
  `torch.save` archive of the payload, which adds the pickle overhead).
- The client run tag drops `--run_name_suffix`.
- The PS launchers pass `--enable_stats_upload --run_name "$GDLT_RUN_NAME"` (since issue #57 the upload
  follows `GDLT_INFLUX_URL`, as on the clients; see "Launchers"); the client launchers share
  `GDLT_RUN_NAME` and set `GDLT_SITE`. `--disable_opentele` and the OpenTelemetry service of
  `docker-compose.yml` are gone (no OpenTelemetry exporter exists in the code).

## Contract v1 (legacy)

`VIS_LEGACY_MEASUREMENT=1` also writes every client report in the v1 layout read by the hand-made
dashboards: measurement `pretraining` / `finetuning` (the task's `measurement`), tags `type` and
`client="Worker <rank>"`, v1 type names (`f1_val`, `em_val` for `eval_f1`, `eval_em`; the v2-only types
are not written). The v1 points follow the v2.1 reports (each report writes its own types). Differences
from the v1 exporter: `loss_eval` is written only after an evaluation (v1 repeated the last value, 0.0
before the first evaluation, in every report); the round-trip and compression types only in the sync
report; the per-iteration report only on logged iterations (v1 reported every iteration with the last
logged loss and failed on iteration 0 when `log_interval` > 1).

## Checking a run

```
scripts/dev/equiv/influx_tool.py count --start <ISO> --stop <ISO> --run <tag>       # points per type|role:rank, tags
scripts/dev/equiv/checks.py telemetry <harness run dir> --clients N [--require ...]  # the contract check of Q5/Q5c/E6
make -C <viz repo> check PROJECT=backbone PROFILE=demo|ops RUN=<tag> FROM=<ISO> TO=<ISO>
```
The harness scenarios Q5, Q5c and E6 (`docs/validation.md`) run the contract check; their settings
(`GDLT_INFLUX_BUCKET`, `GDLT_RUN_TAG`, `GDLT_SITES`) are described in `scripts/dev/equiv/scenarios/_telemetry.sh`.
