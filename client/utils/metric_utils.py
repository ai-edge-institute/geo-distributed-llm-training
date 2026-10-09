import os
import time
import math
import logging
from typing import Optional

from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS

class FluxdbExporter:
    def __init__(self, measurement: str = "pretraining"):
        # secrets
        self.url = os.getenv("VIS_INFLUX_URL") # e.g., "http://192.168.1.101:8086"
        self.org = os.getenv("VIS_INFLUX_ORG") # e.g., "aiedge"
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
        if missing:
            logger = logging.getLogger("Training Log")
            logger.warning(
                "Missing required InfluxDB environment variables: %s. "
                ", ".join(missing),
            )

        # InfluxDB client and write API
        self.client = InfluxDBClient(url=self.url, token=self.token)
        self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
        self._measurement = measurement     # InfluxDB measurement name, from the task (task.measurement)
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
        self.rtt_latest = 0.0               # Latest RTT
        self.rtt_all = 0.0                  # Cumulative RTT
        self.rtt_counter = 0
        self.data_received_tot = 0          # total data received
        self.data_sent_tot = 0              # total data sent

        # metrics: training
        self.loss_eval = 0.0
        self.loss_train = 0.0

        # metrics: system
        self.mem_curr = 0.0
        self.mem_peak = 0.0
        self.mem_resv = 0.0
        self.mem_resv_max = 0.0
        self.gpu_util = 0                   # GPU utilization

        # metrics: payload compression (--payload_compression quant | quant_huffman), of the last gradient
        # upload; None = compression off, nothing is reported
        self.comp_time_quant = None         # quantisation time, s
        self.comp_time_encode = None        # Huffman encoding time, s (-1 without Huffman coding)
        self.comp_payload_sz = None         # compressed payload, MB
        self.comp_overhead_pct = None       # share of the payload that is metadata (shapes, min/max, tree), %
        self.comp_ratio = None              # compressed / uncompressed payload size
        self.skew_factor = None             # skew of the quantised values (-1 without Huffman coding)
        
        # metrics: evaluation of question-answering finetuning (None = not reported)
        self.f1_val = None
        self.em_val = None
    
    def _is_finite(self, x: Optional[float]) -> bool:
        return (x is not None) and isinstance(x, (int, float)) and math.isfinite(float(x))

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
        self.write_api.write(bucket=self.bucket, org=self.org, record=points)
    
    def set_compression_stats(self, stats) -> None:
        """Take the fields of a shared.compression.CompressionStats (the last gradient upload)."""
        self.comp_time_quant = stats.time_quant
        self.comp_time_encode = stats.time_encode
        self.comp_payload_sz = stats.payload_mb
        self.comp_overhead_pct = stats.overhead_pct
        self.comp_ratio = stats.ratio
        self.skew_factor = stats.skew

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

        if self._is_finite(self.loss_train):
            points.append(self._base_point("loss_train").field("value", float(self.loss_train)))
        if self._is_finite(self.loss_eval):
            points.append(self._base_point("loss_eval").field("value", float(self.loss_eval)))
        if self._is_finite(self.f1_val):
            points.append(self._base_point("f1_val").field("value", float(self.f1_val)))
        if self._is_finite(self.em_val):
            points.append(self._base_point("em_val").field("value", float(self.em_val)))

        points.append(self._base_point("mem_curr").field("value", float(self.mem_curr)))
        points.append(self._base_point("mem_peak").field("value", float(self.mem_peak)))
        points.append(self._base_point("mem_resv").field("value", float(self.mem_resv)))
        points.append(self._base_point("mem_resv_max").field("value", float(self.mem_resv_max)))
        # points.append(self._base_point("gpu_util").field("value", float(self.gpu_util)))

        points.append(self._base_point("rtt_latest_ms").field("value", float(self.rtt_latest)))
        if self.rtt_counter > 0:
            _rtt_avg = float(self.rtt_all) / float(self.rtt_counter)
            points.append(self._base_point("rtt_avg_ms").field("value", _rtt_avg))

        points.append(self._base_point("data_received_tot").field("value", float(self.data_received_tot)))
        points.append(self._base_point("data_sent_tot").field("value", float(self.data_sent_tot)))

        if self.comp_ratio is not None:
            for name in ("comp_time_quant", "comp_time_encode", "comp_payload_sz", "comp_overhead_pct",
                         "comp_ratio", "skew_factor"):
                points.append(self._base_point(name).field("value", float(getattr(self, name))))

        self._write_points(points)
        
    def close(self):
        try:
            self.client.close()
        except Exception:
            pass
