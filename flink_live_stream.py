from pyflink.java_gateway import get_gateway
from pyflink.datastream.functions import SourceFunction
from pyflink.common import Types, Time
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.window import TumblingProcessingTimeWindows


def parse_event(line):
    fields = line.strip().split(",")
    return (
        fields[0],
        fields[1],
        int(fields[2]),
        1
    )

def reduce_demand(a, b):
    return (
        a[0],
        a[1],
        a[2] + b[2],
        a[3] + b[3]
    )

env = StreamExecutionEnvironment.get_execution_environment()
env.set_parallelism(1)

# Continuously receive events from a TCP socket
jvm = get_gateway().jvm

socket_source = SourceFunction(
    jvm.org.apache.flink.streaming.api.functions.source.legacy.SocketTextStreamFunction(
        "localhost", 9999, "\n", 0
    )
)

stream = env.add_source(
    socket_source,
    source_name="PricePulse Live Socket",
    type_info=Types.STRING()
)

events = stream.map(
    parse_event,
    output_type=Types.TUPLE([
        Types.STRING(),
        Types.STRING(),
        Types.LONG(),
        Types.LONG()
    ])
)

# Aggregate demand every 5 seconds
results = (
    events
    .key_by(lambda event: (event[0], event[1]))
    .window(TumblingProcessingTimeWindows.of(Time.seconds(5)))
    .reduce(
    reduce_demand,
        output_type=Types.TUPLE([
            Types.STRING(),
            Types.STRING(),
            Types.LONG(),
            Types.LONG()
        ])
    )
)

results.print()

print("PricePulse continuous Flink stream starting...")
env.execute("PricePulse Live Demand Stream")
