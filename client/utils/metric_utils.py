from dataclasses import dataclass

from grpc_observability import OpenTelemetryPlugin
from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider, Counter, Histogram, _Gauge as Gauge
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor


@dataclass
class TrainingMetrics:
    current_learning_rate: Gauge
    current_training_loss: Gauge
    current_validation_loss: Gauge
    steps_per_epoch: Gauge
    epoch: Counter
    round_trip_time: Histogram
    round_trip_time_gauge: Gauge

@dataclass
class GPUMetrics:
    utilization: Gauge

class TelemetryExporter():

    def __init__(self, tls_disabled=True, export_interval=500):
        otel_metric_exporter = OTLPMetricExporter(insecure=tls_disabled)
        otel_span_exporter = OTLPSpanExporter(insecure=tls_disabled)


        otel_metric_reader = PeriodicExportingMetricReader(
            exporter=otel_metric_exporter,
            export_interval_millis=export_interval,
        )
        otel_span_reader = BatchSpanProcessor(
            span_exporter=otel_span_exporter,
        )

        meter_provider = MeterProvider(metric_readers=[otel_metric_reader])
        trace_provider = TracerProvider()
        trace_provider.add_span_processor(otel_span_reader)

        metrics.set_meter_provider(meter_provider)
        trace.set_tracer_provider(trace_provider)

        self.meter_provider = meter_provider
        self.trace_provider = trace_provider


    def training_metrics_factory(self) -> TrainingMetrics:
        otel_meter = self.meter_provider.get_meter(__name__)

        lr_gauge = otel_meter.create_gauge(
            "current_learning_rate", 
            description="Current learning rate of the training process"
        )

        train_loss_gauge = otel_meter.create_gauge(
            "current_train_loss",
            description="Current training loss of the training process"
        )

        val_loss_gauge = otel_meter.create_gauge(
            "current_val_loss",
            description="Current validation loss of the training process"
        )

        steps_per_epoch_gauge = otel_meter.create_gauge(
            "number_of_steps_per_epoch",
            description="Number of steps in a training epoch"
        )

        epoch_counter = otel_meter.create_counter(
            "epoch",
            description="Current epoch of the training process"
        )

        round_trip_time_histogram = otel_meter.create_histogram(
            "round_trip_time", 
            "milliseconds", 
            description="The total round trip time to send local and receive global model updates"
        )

        round_trip_time_gauge = otel_meter.create_gauge(
            "round_trip_time_gauge",
            "milliseconds",
            description="Round trip time"
        )

        return TrainingMetrics(lr_gauge, train_loss_gauge, val_loss_gauge, steps_per_epoch_gauge, epoch_counter, round_trip_time_histogram, round_trip_time_gauge)

    def gpu_metrics_factory(self):
        otel_meter = self.meter_provider.get_meter(__name__)

        gpu_utilization = otel_meter.create_gauge(
            "current_gpu_utilization", 
            description="Current GPU utilization of the training process"
        )

        return GPUMetrics(gpu_utilization)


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