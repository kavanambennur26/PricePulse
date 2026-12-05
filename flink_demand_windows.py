import csv
from datetime import datetime

from pyflink.common import Types, Time, Duration
from pyflink.common.serialization import Encoder
from pyflink.common.watermark_strategy import WatermarkStrategy, TimestampAssigner
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.functions import (
    ProcessWindowFunction,
    ReduceFunction,
)
from pyflink.datastream.window import SlidingEventTimeWindows
from pyflink.datastream.connectors.file_system import FileSource, FileSink, StreamFormat


INPUT_FILE = "data/flink_sample.csv"
OUTPUT_DIR = "reports/flink_sample_output"


class EventTimestampAssigner(TimestampAssigner):
    def extract_timestamp(self, event, record_timestamp):
        return event[0]


class DemandReducer(ReduceFunction):
    def reduce(self, a, b):
        return (max(a[0], b[0]), a[1], a[2], a[3] + b[3], a[4] + b[4])


class WindowResult(ProcessWindowFunction):
    def process(self, key, context, elements):
        row = next(iter(elements))
        quantity, orders = row[3], row[4]
        yield (
            context.window().start,
            context.window().end,
            key[0],
            key[1],
            quantity,
            orders,
        )


def parse_transaction(line):
    fields = next(csv.reader([line]))

    event_time = datetime.fromisoformat(fields[4])
    timestamp_ms = int(event_time.timestamp() * 1000)

    return (
        timestamp_ms,
        fields[1],
        fields[7],
        int(float(fields[3])),
    )


env = StreamExecutionEnvironment.get_execution_environment()
env.set_parallelism(1)

source = FileSource.for_record_stream_format(
    StreamFormat.text_line_format(), INPUT_FILE
).build()

lines = env.from_source(
    source,
    WatermarkStrategy.no_watermarks(),
    "PricePulse Transaction CSV",
)

transactions = (
    lines
    .filter(lambda line: not line.startswith("InvoiceNo,"))
    .map(
        parse_transaction,
        output_type=Types.TUPLE([
            Types.LONG(), Types.STRING(), Types.STRING(), Types.LONG()
        ]),
    )
)

watermarked = transactions.assign_timestamps_and_watermarks(
    WatermarkStrategy
    .for_bounded_out_of_orderness(Duration.of_seconds(10))
    .with_timestamp_assigner(EventTimestampAssigner())
)

aggregated = (
    watermarked
    .map(
        lambda e: (e[0], e[1], e[2], e[3], 1),
        output_type=Types.TUPLE([
            Types.LONG(), Types.STRING(), Types.STRING(),
            Types.LONG(), Types.LONG()
        ]),
    )
    .key_by(lambda event: (event[1], event[2]))
    .window(SlidingEventTimeWindows.of(Time.minutes(5), Time.minutes(1)))
    .reduce(
        DemandReducer(),
        WindowResult(),
        output_type=Types.TUPLE([
            Types.LONG(), Types.LONG(), Types.STRING(),
            Types.STRING(), Types.LONG(), Types.LONG()
        ]),
    )
)

results = aggregated.map(
    lambda row: (
        f"{row[0]},{row[1]},{row[2]},{row[3]},{row[4]},{row[5]}"
    ),
    output_type=Types.STRING(),
)

sink = FileSink.for_row_format(
    OUTPUT_DIR,
    Encoder.simple_string_encoder("UTF-8"),
).build()

results.sink_to(sink)

print("Starting PricePulse Flink sliding-window job...")
env.execute("PricePulse 5-Minute Sliding Windows")
print("Flink sliding-window job completed.")
