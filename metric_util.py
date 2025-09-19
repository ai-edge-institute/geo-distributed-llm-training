import os
import time
import math
from typing import Optional

from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS, ASYNCHRONOUS, WriteOptions
from urllib3.exceptions import ReadTimeoutError
import requests

class FluxdbExporter:
    def __init__(self):
        # secrets
        self.url = os.getenv("E2E3A_INFLUX_URL")
        self.org = os.getenv("E2E3A_INFLUX_ORG")
        self.token = os.getenv("E2E3A_INFLUX_TOKEN")
        self.bucket = "e2e3a_hybrid_lora"
        # InfluxDB client and write API
        self.client = InfluxDBClient(
            url=self.url,
            token=self.token,
            org=self.org,
            timeout=60_000,          # 60s read timeout; raise if needed
            enable_gzip=True
        )
        # batched async writes with built-in retries (recommended)
        self.write_api = self.client.write_api(
            write_options=WriteOptions(
                write_type=ASYNCHRONOUS,
                batch_size=500,          # tune to your event rate
                flush_interval=1_000,    # ms
                jitter_interval=200,     # ms jitter to avoid thundering herd
                retry_interval=5_000,    # ms base retry interval
                max_retries=5,
                max_retry_delay=30_000,  # ms
                exponential_base=2
            )
        )
        # self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
        self._measurement = "hybrid_lora"
        self._client_tag_prefix = "Worker "
        self._should_print_logs = False # if enabled, print logs

        # metrics: identity / progress
        self.this_client_id = -1
        self.epoch_tot = 0                  # total epoch to train
        self.epoch_curr = 0                 # current epoch ID
        self.step_tot = 0                   # total step per epoch
        self.step_curr = 0                  # current step ID
        self.lr_curr = -1.0                  # current learning rate

        # metrics: communication
        self.rtt_latest = -1.0               # Latest RTT
        self.rtt_all = -1.0                  # Cumulative RTT
        self.rtt_counter = 0                # 
        self.idle_latest = -1.0
        self.idle_all = -1.0
        self.data_received_tot = 0          # total data received
        self.data_sent_tot = 0              # total data sent

        # metrics: training
        self.loss_eval = -1.0
        self.loss_train = -1.0
        self.f1_val = -1.0
        self.em_val = -1.0

        # metrics: system
        # self.mem_curr = 0.0
        # self.mem_peak = 0.0
        # self.mem_resv = 0.0
        # self.mem_resv_max = 0.0
        # self.gpu_util = 0                   # GPU utilization

        # metrics: contribution
        self.big_steps_latest = 0
        self.big_steps_all = 0
        
    
    def _is_finite(self, x: Optional[float]) -> bool:
        # return (x is not None) and isinstance(x, (int, float)) and math.isfinite(float(x))
        return (x is not None) and math.isfinite(float(x))
    def _is_positive(self, x: Optional[float]) -> bool:
        return (x is not None) and (float(x)>=0)

    def _base_point(self, metric_type: str) -> Point:
        # prepopulate a Point with standard tags/fields
        p = Point(self._measurement).tag("type", metric_type)
        p = p.tag("client", f"{self._client_tag_prefix}{self.this_client_id}")
        return p
    
    def _write_points(self, points):
        if not points:
            return
        ts = int(time.time_ns())
        for p in points:
            p.time(ts, WritePrecision.NS)
            if self._should_print_logs:
                try:
                    print("Writing:", p.to_line_protocol())
                except Exception as e:
                    print(f"Error while converting point to line protocol: {e}")
        # self.write_api.write(bucket=self.bucket, org=self.org, record=points)
        backoff = 1.0
        for attempt in range(1, 4):  # up to 3 tries
            try:
                self.write_api.write(bucket=self.bucket, org=self.org, record=points)
                return
            except (requests.ReadTimeout, ReadTimeoutError) as e:
                if self._should_print_logs:
                    print(f"[influx] Read timeout on attempt {attempt}: {e}")
            except Exception as e:
                if self._should_print_logs:
                    print(f"[influx] Write error on attempt {attempt}: {e}")
            time.sleep(backoff)
            backoff = min(backoff * 2.0, 8.0)
    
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
        if self._is_positive(self.lr_curr):
            points.append(self._base_point("lr_curr").field("value", float(self.lr_curr)))

        if self._is_positive(self.loss_train):
            points.append(self._base_point("loss_train").field("value", float(self.loss_train)))
        if self._is_positive(self.loss_eval):
            points.append(self._base_point("loss_eval").field("value", float(self.loss_eval)))
        if self._is_positive(self.f1_val):
            points.append(self._base_point("f1_val").field("value", float(self.f1_val)))
        if self._is_positive(self.em_val):
            points.append(self._base_point("em_val").field("value", float(self.em_val)))

        # points.append(self._base_point("mem_curr").field("value", float(self.mem_curr)))
        # points.append(self._base_point("mem_peak").field("value", float(self.mem_peak)))
        # points.append(self._base_point("mem_resv").field("value", float(self.mem_resv)))
        # points.append(self._base_point("mem_resv_max").field("value", float(self.mem_resv_max)))
        # points.append(self._base_point("gpu_util").field("value", float(self.gpu_util)))
        points.append(self._base_point("big_steps_latest").field("value", float(self.big_steps_latest)))
        points.append(self._base_point("big_steps_all").field("value", float(self.big_steps_all)))

        if self._is_positive(self.rtt_latest):
            points.append(self._base_point("rtt_latest_ms").field("value", float(self.rtt_latest)))
        if self.rtt_counter > 0:
            _rtt_avg = float(self.rtt_all) / float(self.rtt_counter)
            points.append(self._base_point("rtt_avg_ms").field("value", _rtt_avg))
        if self._is_positive(self.idle_latest):
            points.append(self._base_point("idle_latest_ms").field("value", float(self.idle_latest)))
        if self.rtt_counter > 0:
            _idle_avg = float(self.idle_all) / float(self.rtt_counter)
            points.append(self._base_point("idle_avg_ms").field("value", _idle_avg))

        points.append(self._base_point("data_received_tot").field("value", float(self.data_received_tot)))
        points.append(self._base_point("data_sent_tot").field("value", float(self.data_sent_tot)))

        self._write_points(points)
        
    def close(self):
        try:
            self.write_api.flush()
        except Exception:
            pass
        try:
            self.client.close()
        except Exception:
            pass