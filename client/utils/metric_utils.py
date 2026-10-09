import os
import time
import math
import logging
from typing import Optional

from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import WriteOptions, WriteType

class FluxdbExporter:
    """
    Pushes training metrics to InfluxDB (v2 API) for the Grafana dashboards.

    Configuration (same variables as the pretraining exporter on main):
      VIS_INFLUX_URL, VIS_INFLUX_ORG, VIS_INFLUX_TOKEN, VIS_INFLUX_BUCKET
      VIS_INFLUX_MEASUREMENT (optional, default "ravan")
    When a required variable is missing the exporter logs a warning and does nothing.

    Writes are batched and sent from a background thread (batch_size=500, 1 s flush,
    retries with exponential back-off), gzip-compressed, 60 s HTTP timeout, so a slow
    or unreachable database never blocks or stops training.
    """

    def __init__(self):
        # secrets
        self.url = os.getenv("VIS_INFLUX_URL")  # e.g., "http://192.168.1.101:8086"
        self.org = os.getenv("VIS_INFLUX_ORG")  # e.g., "aiedge"
        self.token = os.getenv("VIS_INFLUX_TOKEN")
        self.bucket = os.getenv("VIS_INFLUX_BUCKET")

        # validation of secrets
        required_envs = {
            "VIS_INFLUX_URL": self.url,
            "VIS_INFLUX_ORG": self.org,
            "VIS_INFLUX_TOKEN": self.token,
            "VIS_INFLUX_BUCKET": self.bucket,
        }
        missing = [name for name, value in required_envs.items() if not value]
        self.enabled = not missing
        self.client = None
        self.write_api = None
        if missing:
            logging.getLogger("Training Log").warning(
                "Missing InfluxDB environment variables: %s; metrics upload is disabled.",
                ", ".join(missing),
            )
        else:
            # InfluxDB client and batched background write API
            self.client = InfluxDBClient(
                url=self.url,
                token=self.token,
                org=self.org,
                timeout=60_000,          # 60 s HTTP timeout
                enable_gzip=True,
            )
            self.write_api = self.client.write_api(
                write_options=WriteOptions(
                    write_type=WriteType.batching,
                    batch_size=500,
                    flush_interval=1_000,    # ms
                    jitter_interval=200,     # ms
                    retry_interval=5_000,    # ms, base retry interval
                    max_retries=5,
                    max_retry_delay=30_000,  # ms
                    exponential_base=2,
                )
            )
        self._measurement = os.getenv("VIS_INFLUX_MEASUREMENT", "ravan")
        self._client_tag_prefix = "Worker "
        self._should_print_logs = False # if enabled, print logs

        # metrics: identity / progress
        self.this_client_id = -1
        self.epoch_tot = 0                  # total epoch to train
        self.epoch_curr = 0                 # current epoch ID
        self.step_tot = 0                   # total step per epoch
        self.step_curr = 0                  # current step ID
        self.lr_curr = 0.0                  # current learning rate

        # metrics: communication
        self.rtt_latest = -1.0              # latest sync: send time (ms)
        self.rtt_all = 0.0                  # cumulative send time (ms)
        self.rtt_counter = 0                # number of syncs
        self.idle_latest = -1.0             # latest sync: time waiting for/receiving the PS update (ms)
        self.idle_all = 0.0                 # cumulative idle time (ms)
        self.data_received_tot = 0          # total bytes received from the PS
        self.data_sent_tot = 0              # total bytes sent to the PS

        # metrics: training
        self.loss_eval = 0.0
        self.loss_train = 0.0
        self.time_train_ms = 0.0
        self.f1_val = -1.0                  # QA validation F1 (%), -1 = not measured
        self.em_val = -1.0                  # QA validation exact match (%), -1 = not measured

        # metrics: contribution
        self.big_steps_latest = 0           # big steps since the last sync
        self.big_steps_all = 0              # big steps in total

        # metrics: system
        self.gpu_util = 0                   # GPU utilization

    def _is_finite(self, x: Optional[float]) -> bool:
        return (x is not None) and isinstance(x, (int, float)) and math.isfinite(float(x))

    def _is_positive(self, x: Optional[float]) -> bool:
        return self._is_finite(x) and float(x) >= 0

    def _base_point(self, metric_type: str) -> Point:
        # prepopulate a Point with standard tags/fields
        p = Point(self._measurement).tag("type", metric_type)
        p = p.tag("client", f"{self._client_tag_prefix}{self.this_client_id}")
        return p
    
    def _write_points(self, points):
        if not points or not self.enabled:
            return
        ts = int(time.time_ns())
        for p in points:
            p.time(ts, WritePrecision.NS)
            if self._should_print_logs:
                try:
                    print("Writing:", p.to_line_protocol())
                except Exception as e:
                    print(f"Error while converting point to line protocol: {e}")
        try:
            self.write_api.write(bucket=self.bucket, org=self.org, record=points)
        except Exception as e:
            # batching writes only queue here; never let metrics stop training
            if self._should_print_logs:
                print(f"[influx] write error: {e}")
    
    def report_gpu_utilization(self, value: int | float  | None) -> None:
        if value is None:
            return
        p = self._base_point("gpu_util").field("value", float(value))
        self._write_points([p])

    def report(self):
        points = []

        points.append(self._base_point("epoch_tot").field("value", float(self.epoch_tot)))
        points.append(self._base_point("epoch_curr").field("value", float(self.epoch_curr)))
        points.append(self._base_point("step_tot").field("value", float(self.step_tot)))
        points.append(self._base_point("step_curr").field("value", float(self.step_curr)))
        points.append(self._base_point("lr_curr").field("value", float(self.lr_curr)))

        # if self._is_finite(self.loss_train):
        points.append(self._base_point("loss_train").field("value", float(self.loss_train)))
        if self._is_finite(self.loss_eval):
            points.append(self._base_point("loss_eval").field("value", float(self.loss_eval)))
        if self._is_positive(self.f1_val):
            points.append(self._base_point("f1_val").field("value", float(self.f1_val)))
        if self._is_positive(self.em_val):
            points.append(self._base_point("em_val").field("value", float(self.em_val)))
        points.append(self._base_point("time_train_ms").field("value", float(self.time_train_ms)))

        points.append(self._base_point("gpu_util").field("value", float(self.gpu_util)))

        points.append(self._base_point("big_steps_latest").field("value", float(self.big_steps_latest)))
        points.append(self._base_point("big_steps_all").field("value", float(self.big_steps_all)))

        if self._is_positive(self.rtt_latest):
            points.append(self._base_point("rtt_latest_ms").field("value", float(self.rtt_latest)))
        if self._is_positive(self.idle_latest):
            points.append(self._base_point("idle_latest_ms").field("value", float(self.idle_latest)))
        if self.rtt_counter > 0:
            points.append(self._base_point("rtt_avg_ms").field("value", float(self.rtt_all) / float(self.rtt_counter)))
            points.append(self._base_point("idle_avg_ms").field("value", float(self.idle_all) / float(self.rtt_counter)))

        points.append(self._base_point("data_received_tot").field("value", float(self.data_received_tot)))
        points.append(self._base_point("data_sent_tot").field("value", float(self.data_sent_tot)))

        self._write_points(points)
        
    def close(self):
        if self.write_api is not None:
            try:
                self.write_api.flush()
            except Exception:
                pass
            try:
                self.write_api.close()
            except Exception:
                pass
        try:
            if self.client is not None:
                self.client.close()
        except Exception:
            pass
