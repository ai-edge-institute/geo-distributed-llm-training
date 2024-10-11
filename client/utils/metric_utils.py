from dataclasses import dataclass

from grpc_observability import OpenTelemetryPlugin
from opentelemetry import metrics
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider, Counter
from opentelemetry.sdk.metrics.export import Gauge
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor


@dataclass
class TrainingMetrics:
    current_learning_rate: Gauge
    current_training_loss: Gauge
    current_validation_loss: Gauge
    current_training_mfu: Gauge
    steps_per_epoch: Gauge
    epoch: Counter

def initialize_meter_provider(tls_enabled=False, export_interval=500):
    otel_exporter = OTLPMetricExporter(insecure=tls_enabled)
    otel_reader = PeriodicExportingMetricReader(
        exporter=otel_exporter,
        export_interval_millis=export_interval,
    )
    meter_provider = MeterProvider(metric_readers=[otel_reader])
    return meter_provider

def training_metrics_factory(meter_provider: MeterProvider):
    metrics.set_meter_provider(meter_provider)
    otel_meter = metrics.get_meter(__name__)

    lr_gauge = otel_meter.create_gauge(
        "current_learning_rate", 
        description="Current learning rate of the training process"
    )

    train_loss_gauge = otel_meter.create_gauge(
        "current_train_loss",
        description="Current training loss of the training process"
    )

    train_mfu_gauge = otel_meter.create_gauge(
        "current_train_mfu",
        description="Current training MFU of the training process"
    )

    val_loss_gauge = otel_meter.create_gauge(
        "current_val_loss",
        description="Current validation loss of the training process"
    )

    epoch_counter = otel_meter.create_counter(
        "epoch",
        description="Current epoch of the training process"
    )

    steps_per_epoch_gauge = otel_meter.create_gauge(
        "number_of_steps_per_epoch",
        description="Number of steps in a training epoch"
    )

    return TrainingMetrics(lr_gauge, train_loss_gauge, val_loss_gauge, train_mfu_gauge, steps_per_epoch_gauge, epoch_counter)

@dataclass
class gRPCInstrumentor():
    meter_provider: MeterProvider
    otel_plugin: OpenTelemetryPlugin = None

    def instrument(self):
        self.otel_plugin = OpenTelemetryPlugin(
            meter_provider=self.meter_provider
        )
        self.otel_plugin.register_global()
    
    def cleanup(self):
        self.otel_plugin.deregister_global()