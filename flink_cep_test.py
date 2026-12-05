
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.common.typeinfo import Types
from pyflink.java_gateway import get_gateway

print("Starting PricePulse CEP event detection...")

env = StreamExecutionEnvironment.get_execution_environment()
env.set_parallelism(1)

# Synthetic transaction demand events:
# Three consecutive high-demand events for Product A.
events = [
    ("Product A", 15),
    ("Product A", 18),
    ("Product A", 22),
    ("Product B", 5),
    ("Product B", 7),
]

# Create a Flink DataStream.
stream = env.from_collection(
    collection=events,
    type_info=Types.TUPLE([Types.STRING(), Types.INT()])
)

gateway = get_gateway()
jvm = gateway.jvm

# Create a Java CEP pattern: three consecutive high-demand events.
pattern = (
    jvm.org.apache.flink.cep.pattern.Pattern
    .begin("high_demand")
    .where(
        jvm.org.apache.flink.api.java.functions.KeySelector()
    )
)
