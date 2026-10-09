"""Contract-v1 module name of the client telemetry exporter (kept for existing imports).

The exporter lives in ``client/utils/telemetry.py`` (contract v2: bucket ``$VIS_INFLUX_BUCKET``, measurement
``backbone``, tags run/site/rank/role/task/method/type, field ``value``; see ``docs/telemetry.md``).
``FluxdbExporter`` writes the contract-v2 points, and also the v1 measurement (``pretraining`` /
``finetuning``, tags ``type`` and ``client="Worker N"``) when ``VIS_LEGACY_MEASUREMENT=1``.
"""

from client.utils.telemetry import FluxdbExporter, TelemetryExporter  # noqa: F401
