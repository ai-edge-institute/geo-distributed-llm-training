"""Telemetry contract v2.1: InfluxDB points of the clients and the parameter server (issue #14, P5; #38, P7.3).

One bucket, one measurement, one field; the metric name is the tag ``type``:

* bucket ``$GDLT_INFLUX_BUCKET`` (real runs: ``gdlt_backbone``), measurement ``backbone``, field ``value``;
* tags on every point: ``run`` (the base run name), ``site`` (``$GDLT_SITE``, default the hostname), ``rank``
  (client rank, or ``ps``), ``role`` (``client`` | ``ps``), ``task`` (``pretrain`` | ``finetune``),
  ``method`` (``none`` | ``lora`` | ``ravan`` | ``hybrid_lora``), ``type``; ``gpu_util`` points also carry
  ``gpu`` (the local rank of the process that polled it);
* every report carries only what its event measured (step, eval or sync report; v2.1), and all points of
  one report share one timestamp (the dashboards pivot ``loss_train`` / ``eval_f1`` on ``step_curr`` by
  timestamp).

The types, units and cadences are listed in ``docs/telemetry.md`` (and in the visualisation repository's
``docs/data-contract-backbone.md``, which the dashboards ``backbone-demo`` / ``backbone-ops`` read).

Writing is asynchronous: ``report()`` formats line protocol and puts it on a queue; a daemon thread posts
batches to ``/api/v2/write`` (every second or every 1000 lines; ``REQUEST_TIMEOUT`` per request), retries a failed
batch with back-off and drops it after the last attempt, so a missing or slow database never stalls training. The
first failed write is logged at once with the URL and the error, later failures at most once a minute
(``FAILURE_REPORT_EVERY``) with the points dropped so far, and the recovery once. ``close()`` flushes what is queued,
waiting at most ``CLOSE_TIMEOUT`` seconds (one attempt per batch, no back-off), and stops the thread. The client and
the PS refuse ``--enable_stats_upload`` without the InfluxDB settings at start-up. Standard library only.

``VIS_LEGACY_MEASUREMENT=1`` additionally writes the contract-v1 points (measurement ``pretraining`` /
``finetuning``, tags ``type`` and ``client="Worker N"``, v1 type names) of every client report, for the
hand-made dashboards that still read v1.
"""

import gzip
import logging
import math
import os
import queue
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

MEASUREMENT = "backbone"
logger = logging.getLogger("Training Log")

# contract-v1 names of the v2 types written in legacy mode (types absent here are v2-only)
_V1_NAMES = {
    "epoch_tot": "epoch_tot", "epoch_curr": "epoch_curr", "step_tot": "step_tot", "step_curr": "step_curr",
    "lr_curr": "lr_curr", "loss_train": "loss_train", "loss_eval": "loss_eval",
    "eval_f1": "f1_val", "eval_em": "em_val",
    "mem_curr": "mem_curr", "mem_peak": "mem_peak", "mem_resv": "mem_resv", "mem_resv_max": "mem_resv_max",
    "gpu_util": "gpu_util", "rtt_latest_ms": "rtt_latest_ms", "rtt_avg_ms": "rtt_avg_ms",
    "data_received_tot": "data_received_tot", "data_sent_tot": "data_sent_tot",
    "comp_time_quant": "comp_time_quant", "comp_time_encode": "comp_time_encode",
    "comp_payload_sz": "comp_payload_sz", "comp_overhead_pct": "comp_overhead_pct",
    "comp_ratio": "comp_ratio", "skew_factor": "skew_factor",
}
COMPRESSION_TYPES = ("comp_time_quant", "comp_time_encode", "comp_payload_sz", "comp_overhead_pct",
                     "comp_ratio", "skew_factor")
MB = 1024 * 1024   # the exporters' "MB" (data_*_tot, comp_payload_sz) are MiB, as the parameter client counts
REQUEST_TIMEOUT = 10.0      # seconds per write request
CLOSE_TIMEOUT = 5.0         # seconds close() waits for the queue to drain (the end of a run, a failing client)
FAILURE_REPORT_EVERY = 60.0 # seconds between two log lines of a continuing write failure


def _finite(x):
    if x is None or isinstance(x, bool):
        return False
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _esc_tag(v):
    """Line-protocol escaping of a tag key or value (commas, spaces, equals signs)."""
    return str(v).replace("\\", "\\\\").replace(",", "\\,").replace(" ", "\\ ").replace("=", "\\=")


def _esc_meas(v):
    return str(v).replace("\\", "\\\\").replace(",", "\\,").replace(" ", "\\ ")


def env_flag(name):
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def default_site():
    return os.getenv("GDLT_SITE") or socket.gethostname().split(".")[0] or "unknown"


INFLUX_KEYS = ("URL", "ORG", "TOKEN", "BUCKET")


def influx_settings():
    """The InfluxDB connection from the environment: ``GDLT_INFLUX_{URL,ORG,TOKEN,BUCKET}``, each falling back
    to the older ``VIS_INFLUX_*`` name. Returns ({key: value or None}, [the VIS_INFLUX_* names used])."""
    values, legacy = {}, []
    for k in INFLUX_KEYS:
        v = os.getenv(f"GDLT_INFLUX_{k}")
        if not v and os.getenv(f"VIS_INFLUX_{k}"):
            v = os.getenv(f"VIS_INFLUX_{k}")
            legacy.append(f"VIS_INFLUX_{k}")
        values[k] = v or None
    return values, legacy


class InfluxWriter:
    """Asynchronous batched line-protocol writer for the InfluxDB v2 HTTP API.

    Connection from ``GDLT_INFLUX_URL``, ``GDLT_INFLUX_ORG``, ``GDLT_INFLUX_TOKEN``, ``GDLT_INFLUX_BUCKET``
    (each falls back to ``VIS_INFLUX_*`` with a one-line notice). Without them the writer is disabled (a
    warning, then every write is dropped).
    """

    def __init__(self, *, batch_size=1000, flush_interval=1.0, max_retries=5, retry_delay=1.0,
                 max_queue=200_000, timeout=REQUEST_TIMEOUT):
        cfg, legacy = influx_settings()
        self.url = (cfg["URL"] or "").rstrip("/")
        self.org = cfg["ORG"]
        self.token = cfg["TOKEN"]
        self.bucket = cfg["BUCKET"]
        if legacy:
            logger.warning("Telemetry: using the deprecated %s; set GDLT_INFLUX_* instead", ", ".join(legacy))
        missing = [f"GDLT_INFLUX_{k}" for k in INFLUX_KEYS if not cfg[k]]
        self.enabled = not missing
        if missing:
            logger.warning("Telemetry disabled: missing InfluxDB environment variables %s", ", ".join(missing))
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.stats = {"queued": 0, "written": 0, "dropped": 0, "failed_batches": 0}
        self._failing = False      # the last write attempt failed (reported)
        self._last_report = 0.0    # time of the last failure line
        self._q = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._thread = None
        if self.enabled:
            q = urllib.parse.urlencode({"org": self.org, "bucket": self.bucket, "precision": "ns"})
            self._endpoint = f"{self.url}/api/v2/write?{q}"
            self._thread = threading.Thread(target=self._run, name="telemetry-writer", daemon=True)
            self._thread.start()

    def write_lines(self, lines):
        if not self.enabled or self._stop.is_set():
            return
        for line in lines:
            try:
                self._q.put_nowait(line)
                self.stats["queued"] += 1
            except queue.Full:
                self.stats["dropped"] += 1

    def _drain(self, limit):
        out = []
        while len(out) < limit:
            try:
                out.append(self._q.get_nowait())
            except queue.Empty:
                break
        return out

    def _failed(self, error):
        """A write attempt failed: the first failure (or the first after a recovery) is logged at once, a continuing
        one at most every FAILURE_REPORT_EVERY seconds."""
        now = time.time()
        if not self._failing:
            self._failing = True
            self._last_report = now
            logger.warning("Telemetry: cannot write to InfluxDB %s (%s); points are retried, then dropped (reported "
                           "again at most once a minute)", self.url, error)
        elif now - self._last_report >= FAILURE_REPORT_EVERY:
            self._last_report = now
            logger.warning("Telemetry: InfluxDB %s still failing (%s): %d points dropped so far, %d queued",
                           self.url, error, self.stats["dropped"], self._q.qsize())

    def _post(self, lines):
        body = gzip.compress(("\n".join(lines) + "\n").encode("utf-8"))
        delay = self.retry_delay
        # once close() was called: one attempt per batch, no back-off (close() waits CLOSE_TIMEOUT at most)
        attempts = 1 if self._stop.is_set() else self.max_retries
        for attempt in range(1, attempts + 1):
            req = urllib.request.Request(self._endpoint, data=body, method="POST", headers={
                "Authorization": f"Token {self.token}", "Content-Type": "text/plain; charset=utf-8",
                "Content-Encoding": "gzip"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    r.read()
                self.stats["written"] += len(lines)
                if self._failing:
                    self._failing = False
                    logger.warning("Telemetry: writes to InfluxDB %s succeed again (%d points were dropped)",
                                   self.url, self.stats["dropped"])
                return True
            except urllib.error.HTTPError as e:
                # 4xx other than 429: the batch itself is bad (or the token / bucket), retrying will not help
                if 400 <= e.code < 500 and e.code != 429:
                    self._failed(f"HTTP {e.code}: a batch of {len(lines)} points refused and dropped")
                    break
                err = f"HTTP {e.code}"
            except Exception as e:   # URLError, timeouts, connection resets
                err = f"{type(e).__name__}: {getattr(e, 'reason', e)}"
            self._failed(err)
            # the back-off ends early when close() is called; closing: no more attempts for this batch
            if self._stop.is_set() or (attempt < attempts and self._stop.wait(delay)):
                break
            delay = min(delay * 2, 30.0)
        self.stats["failed_batches"] += 1
        self.stats["dropped"] += len(lines)
        return False

    def _run(self):
        while not self._stop.is_set():
            self._stop.wait(self.flush_interval)
            while True:
                batch = self._drain(self.batch_size)
                if not batch:
                    break
                self._post(batch)
                if len(batch) < self.batch_size:
                    break
        # final flush after close()
        while True:
            batch = self._drain(self.batch_size)
            if not batch:
                break
            self._post(batch)

    def close(self, timeout=CLOSE_TIMEOUT):
        """Flush what is queued (waiting at most ``timeout`` seconds, one attempt per batch) and stop the writer
        thread; with write failures one summary line."""
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout)
        if self._thread.is_alive():
            logger.warning("Telemetry: close() gave up after %.0f s with %d points still queued (InfluxDB %s does "
                           "not answer)", timeout, self._q.qsize(), self.url)
        if self.stats["dropped"] or self._thread.is_alive():
            logger.warning("Telemetry: %d points written, %d dropped, %d not sent", self.stats["written"],
                           self.stats["dropped"], self._q.qsize())
        self._thread = None


class _Tagged:
    """Common part of the client and PS exporters: the tag set and the line formatting."""

    role = "client"

    def __init__(self, *, run, rank, task, method, site=None, writer=None):
        self.run = run or "unnamed"
        self.rank = rank
        self.task = task or "pretrain"
        self.method = method or "none"
        self.site = site or default_site()
        self.writer = writer if writer is not None else InfluxWriter()

    def _tags(self):
        return (f"run={_esc_tag(self.run)},site={_esc_tag(self.site)},rank={_esc_tag(self.rank)},"
                f"role={_esc_tag(self.role)},task={_esc_tag(self.task)},method={_esc_tag(self.method)}")

    def _lines(self, values, ts, extra_tags=""):
        """values: ordered (type, value) pairs; non-finite values are skipped. extra_tags: ``,k=v`` text
        appended to the tag set (already escaped)."""
        tags = self._tags() + extra_tags
        m = _esc_meas(MEASUREMENT)
        return [f"{m},{tags},type={_esc_tag(t)} value={float(v)!r} {ts}" for t, v in values if _finite(v)]

    def close(self):
        self.writer.close()


class TelemetryExporter(_Tagged):
    """Client exporter (``role=client``). The training loop sets the attributes and calls ``report()``
    (the step report of every logged iteration), ``report(evaluated=True)`` (the eval report, after an
    evaluation) and ``report(synced=True)`` (the sync report, once per sync round, from ``SyncManager``);
    the GPU polling thread calls ``report_gpu_utilization``. Each report carries only the types its event
    measured (see ``_values``; contract v2.1).

    The attribute names are those of the contract-v1 ``FluxdbExporter`` (kept for the call sites); the
    rank tag is ``this_client_id`` (``--stats_upload_rank``, default ``--rpc_worker_rank``); ``gpu`` is the
    local rank of this process, written as the ``gpu`` tag of its ``gpu_util`` points.
    """

    role = "client"

    def __init__(self, measurement="pretraining", *, run=None, task=None, method=None, site=None,
                 rank=None, gpu=None, writer=None):
        super().__init__(run=run, rank=rank, task=task, method=method, site=site, writer=writer)
        self.legacy_measurement = measurement if env_flag("VIS_LEGACY_MEASUREMENT") else None
        self.this_client_id = -1 if rank is None else rank
        self.gpu = gpu

        # progress / learning (every report)
        self.epoch_tot = 0
        self.epoch_curr = 0
        self.step_tot = 0
        self.step_curr = 0
        self.lr_curr = 0.0
        self.loss_train = None
        # evaluation (written only by report(evaluated=True))
        self.loss_eval = None
        self.eval_f1 = None
        self.eval_em = None
        # system (every report)
        self.mem_curr = 0.0
        self.mem_peak = 0.0
        self.mem_resv = 0.0
        self.mem_resv_max = 0.0
        # communication: cumulative MB (every report), round trip (sync reports)
        self.data_received_tot = 0.0
        self.data_sent_tot = 0.0
        self.rtt_latest = 0.0
        self.rtt_all = 0.0
        self.rtt_counter = 0
        # timing phases of the last sync round, seconds (sync reports)
        self.compute_time = None
        self.up_time = None
        self.wait_time = None
        self.down_time = None
        # payload compression of the last upload (None = off; sync reports)
        self.comp_time_quant = None
        self.comp_time_encode = None
        self.comp_payload_sz = None
        self.comp_overhead_pct = None
        self.comp_ratio = None
        self.skew_factor = None
        # hybrid LoRA (None = not hybrid; sync reports)
        self.idle_latest_ms = None
        self.idle_all_ms = 0.0
        self.big_steps_latest = None
        self.big_steps_all = 0

    # v1 attribute names of the QA metrics
    @property
    def f1_val(self):
        return self.eval_f1

    @f1_val.setter
    def f1_val(self, v):
        self.eval_f1 = v

    @property
    def em_val(self):
        return self.eval_em

    @em_val.setter
    def em_val(self, v):
        self.eval_em = v

    @property
    def rank(self):
        return self.this_client_id

    @rank.setter
    def rank(self, v):
        self.this_client_id = -1 if v is None else v

    # ------------------------------------------------------------------ setters used by the sync manager

    def set_compression_stats(self, stats):
        """Take the fields of a shared.compression.CompressionStats (the last gradient upload)."""
        self.comp_time_quant = stats.time_quant
        self.comp_time_encode = stats.time_encode
        self.comp_payload_sz = stats.payload_mb
        self.comp_overhead_pct = stats.overhead_pct
        self.comp_ratio = stats.ratio
        self.skew_factor = stats.skew

    def set_sync_timing(self, compute_time, up_time, wait_time, down_time):
        self.compute_time, self.up_time, self.wait_time, self.down_time = compute_time, up_time, wait_time, down_time

    def set_hybrid(self, idle_ms, big_steps):
        """Hybrid LoRA: idle time before the sync (the barrier wait, ms) and the big steps of the round."""
        self.idle_latest_ms = idle_ms
        self.idle_all_ms += idle_ms
        self.big_steps_latest = big_steps
        self.big_steps_all += big_steps

    # ------------------------------------------------------------------ reports

    def _values(self, synced, evaluated):
        """The (type, value) pairs of one report. Contract v2.1: every report has ``epoch_curr`` and
        ``step_curr`` (alignment); the step report adds progress, ``lr_curr``, ``loss_train`` and memory;
        the eval report the evaluation results; the sync report the communication types. A value is never
        resent by a report whose event did not measure it."""
        v = [("epoch_curr", self.epoch_curr), ("step_curr", self.step_curr)]
        if evaluated:
            v += [("loss_eval", self.loss_eval), ("eval_f1", self.eval_f1), ("eval_em", self.eval_em)]
        elif synced:
            v += [("data_received_tot", self.data_received_tot), ("data_sent_tot", self.data_sent_tot),
                  ("rtt_latest_ms", self.rtt_latest)]
            if self.rtt_counter > 0:
                v += [("rtt_avg_ms", float(self.rtt_all) / float(self.rtt_counter))]
            v += [("compute_time", self.compute_time), ("up_time", self.up_time),
                  ("wait_time", self.wait_time), ("down_time", self.down_time),
                  ("bytes_up", round(float(self.data_sent_tot) * MB)),
                  ("bytes_down", round(float(self.data_received_tot) * MB))]
            if self.comp_ratio is not None:
                v += [(name, getattr(self, name)) for name in COMPRESSION_TYPES]
            if self.big_steps_latest is not None:
                v += [("idle_latest_ms", self.idle_latest_ms),
                      ("idle_avg_ms", self.idle_all_ms / max(self.rtt_counter, 1)),
                      ("big_steps_latest", self.big_steps_latest), ("big_steps_all", self.big_steps_all)]
        else:
            v += [("epoch_tot", self.epoch_tot), ("step_tot", self.step_tot), ("lr_curr", self.lr_curr),
                  ("loss_train", self.loss_train),
                  ("mem_curr", self.mem_curr), ("mem_peak", self.mem_peak), ("mem_resv", self.mem_resv),
                  ("mem_resv_max", self.mem_resv_max)]
        return v

    def _legacy_lines(self, values, ts):
        client = _esc_tag(f"Worker {self.this_client_id}")
        m = _esc_meas(self.legacy_measurement)
        return [f"{m},type={_esc_tag(_V1_NAMES[t])},client={client} value={float(x)!r} {ts}"
                for t, x in values if t in _V1_NAMES and _finite(x)]

    def _emit(self, values, extra_tags=""):
        ts = time.time_ns()   # one timestamp for every point of the report
        lines = self._lines(values, ts, extra_tags)
        if self.legacy_measurement:
            lines += self._legacy_lines(values, ts)
        self.writer.write_lines(lines)

    def report(self, *, synced=False, evaluated=False):
        self._emit(self._values(synced, evaluated))

    def report_gpu_utilization(self, value):
        if value is None:
            return
        self._emit([("gpu_util", float(value))], "" if self.gpu is None else f",gpu={_esc_tag(self.gpu)}")


class PSTelemetryExporter(_Tagged):
    """Parameter-server exporter (``role=ps``, ``rank=ps``): one point per type per completed round, all
    at one timestamp (``round``, ``aggregated_workers``, ``bytes_in``, ``bytes_out``, ``allreduce_ms``, and
    ``comp_ratio`` with payload compression)."""

    role = "ps"

    def __init__(self, *, run, task="pretrain", method="none", site=None, writer=None):
        super().__init__(run=run, rank="ps", task=task, method=method, site=site, writer=writer)

    def report_round(self, round_, aggregated_workers, bytes_in, bytes_out, allreduce_ms=0.0, comp_ratio=None,
                     stale_updates=None, dropped_workers=None):
        values = [("round", round_), ("aggregated_workers", aggregated_workers), ("bytes_in", bytes_in),
                  ("bytes_out", bytes_out), ("allreduce_ms", allreduce_ms)]
        if comp_ratio is not None:
            values.append(("comp_ratio", comp_ratio))
        if stale_updates is not None:
            values.append(("stale_updates", stale_updates))
        if dropped_workers is not None:
            values.append(("dropped_workers", dropped_workers))
        self.writer.write_lines(self._lines(values, time.time_ns()))


class PSRoundStats:
    """Per-round counters of a parameter server, written through a ``PSTelemetryExporter``.

    The PS calls ``received()`` for every client update, ``aggregated()`` when the round's updates are
    merged (this snapshots the bytes received since the previous aggregation, so an early upload of the
    next round is not counted in this one), ``sent()`` for every copy of the merged parameters, and
    ``notified(expected)`` for every client acknowledgement; the round's points are written when
    ``expected`` acknowledgements arrived (every client has the new parameters). ``stale()`` counts an
    update discarded because it was based on an older model version; the count of a round is written as
    ``stale_updates`` when ``report_stale`` is set (the PS runs with ``--round_timeout``) or when it is not
    zero. ``dropped()`` counts a client dropped for a missing acknowledgement (``--ack_timeout``), written as
    ``dropped_workers`` with the round it happened in (or the next one) when not zero. Not thread-safe: the PS
    calls it under its own lock.
    """

    def __init__(self, exporter):
        self.exporter = exporter
        self.round = 0
        self._pending_in = 0
        self._pending_payload = 0
        self._pending_raw = 0
        self._pending_stale = 0
        self._pending_dropped = 0
        self.report_stale = False
        self._open = None   # the aggregated round waiting for its acknowledgements

    def received(self, nbytes, raw_bytes=None):
        """One client update of ``nbytes`` on the wire (``raw_bytes``: its uncompressed size, compression on)."""
        self._pending_in += int(nbytes)
        if raw_bytes:
            self._pending_payload += int(nbytes)
            self._pending_raw += int(raw_bytes)

    def stale(self):
        """One client update discarded as stale (based on an older model version)."""
        self._pending_stale += 1

    def dropped(self):
        """One client dropped for a missing acknowledgement (--ack_timeout)."""
        if self._open is not None:
            self._open["dropped"] += 1
        else:
            self._pending_dropped += 1

    def aggregated(self, workers, allreduce_s=0.0):
        if self._open is not None:   # the previous round never got all its acknowledgements
            self._complete()
        ratio = self._pending_payload / self._pending_raw if self._pending_raw else None
        self._open = {"bytes_in": self._pending_in, "workers": int(workers),
                      "allreduce_ms": float(allreduce_s) * 1000.0, "comp_ratio": ratio,
                      "bytes_out": 0, "acks": 0, "stale": self._pending_stale, "dropped": self._pending_dropped}
        self._pending_in = self._pending_payload = self._pending_raw = self._pending_stale = 0
        self._pending_dropped = 0

    def sent(self, nbytes):
        if self._open is not None:
            self._open["bytes_out"] += int(nbytes)

    def notified(self, expected):
        if self._open is None:
            return
        self._open["acks"] += 1
        if self._open["acks"] >= expected:
            self._complete()

    def _complete(self):
        r, self._open = self._open, None
        self.round += 1
        stale = r["stale"] if (self.report_stale or r["stale"]) else None
        self.exporter.report_round(self.round, r["workers"], r["bytes_in"], r["bytes_out"], r["allreduce_ms"],
                                   r["comp_ratio"], stale_updates=stale, dropped_workers=r["dropped"] or None)

    def close(self):
        if self._open is not None:
            self._complete()
        self.exporter.close()


def ps_exporter_from_args(args, task, method):
    """Build the PS exporter of ``--enable_stats_upload`` (None when off). The run tag is ``--run_name``,
    else ``$GDLT_RUN_NAME``; the site is ``$GDLT_SITE`` (default the hostname)."""
    if not getattr(args, "enable_stats_upload", False):
        return None
    run = getattr(args, "run_name", None) or os.getenv("GDLT_RUN_NAME")
    if not run:
        run = f"ps-{getattr(args, 'rpc_master_port', 'unknown')}"
        logger.warning("PS telemetry: no --run_name / GDLT_RUN_NAME; tagging the points run=%s", run)
    return PSRoundStats(PSTelemetryExporter(run=run, task=task, method=method or "none"))
