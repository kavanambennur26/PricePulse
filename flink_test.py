from pyflink.datastream import StreamExecutionEnvironment

env = StreamExecutionEnvironment.get_execution_environment()
env.set_parallelism(1)

transactions = env.from_collection([
    "Transaction 1: Product A, Quantity 5",
    "Transaction 2: Product B, Quantity 8",
    "Transaction 3: Product A, Quantity 12",
])

transactions.print()
env.execute("PricePulse First Flink Job")
