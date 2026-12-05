
package cep_java;

import org.apache.flink.cep.CEP;
import org.apache.flink.cep.PatternSelectFunction;
import org.apache.flink.cep.PatternStream;
import org.apache.flink.cep.pattern.Pattern;
import org.apache.flink.cep.pattern.conditions.SimpleCondition;
import org.apache.flink.streaming.api.datastream.DataStream;
import org.apache.flink.streaming.api.environment.StreamExecutionEnvironment;
import org.apache.flink.streaming.api.functions.timestamps.AscendingTimestampExtractor;
import org.apache.flink.api.common.typeinfo.Types;
import org.apache.flink.api.common.functions.MapFunction;

import java.util.Arrays;
import java.util.List;
import java.time.Duration;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;

public class FlashSaleDetector {

    private static final HttpClient HTTP_CLIENT =
            HttpClient.newHttpClient();

    private static final String API_URL =
            "http://127.0.0.1:8000/flash-sale-event";

    public static class DemandEvent {
        public int demand;
        public long processingStartNanos;
        public long eventTimestamp;

        public DemandEvent() {}

        public DemandEvent(int demand, long start, long timestamp) {
            this.demand = demand;
            this.processingStartNanos = start;
            this.eventTimestamp = timestamp;
        }
    }

    public static void main(String[] args) throws Exception {

        System.out.println("==================================");
        System.out.println("PRICEPULSE CEP LATENCY TEST");
        System.out.println("==================================");

        StreamExecutionEnvironment env =
                StreamExecutionEnvironment.getExecutionEnvironment();

        env.setParallelism(1);

        List<Integer> demandEvents =
                Arrays.asList(15, 18, 22, 5, 7);

        DataStream<DemandEvent> stream =
                env.fromCollection(demandEvents, Types.INT)
                   .map(new MapFunction<Integer, DemandEvent>() {
                       @Override
                       public DemandEvent map(Integer value) {
                           return new DemandEvent(
                               value,
                               System.nanoTime(),
                               System.currentTimeMillis()
                           );
                       }
                   })
                   .returns(Types.POJO(DemandEvent.class))
                   .assignTimestampsAndWatermarks(
                       new AscendingTimestampExtractor<DemandEvent>() {
                           @Override
                           public long extractAscendingTimestamp(
                                   DemandEvent event) {
                               return event.eventTimestamp;
                           }
                       }
                   );

        stream.map(event -> "Input demand: " + event.demand)
              .print("INPUT");

        Pattern<DemandEvent, DemandEvent> pattern =
                Pattern.<DemandEvent>begin("high_demand")
                        .where(new SimpleCondition<DemandEvent>() {
                            @Override
                            public boolean filter(DemandEvent event) {
                                return event.demand >= 15;
                            }
                        })
                        .times(3)
                        .consecutive()
                        .within(Duration.ofSeconds(10));

        PatternStream<DemandEvent> patternStream =
                CEP.pattern(stream, pattern);

        DataStream<String> alerts =
                patternStream.select(
                    (PatternSelectFunction<DemandEvent, String>) match -> {

                        List<DemandEvent> values =
                                match.get("high_demand");

                        double latencyMs =
                                (System.nanoTime()
                                - values.get(0).processingStartNanos)
                                / 1_000_000.0;

                        String payload = String.format(
                            "{\"detected\":true,"
                            + "\"event_count\":%d,"
                            + "\"processing_latency_ms\":%.3f,"
                            + "\"source\":\"Flink CEP\"}",
                            values.size(),
                            latencyMs
                        );

                        String apiStatus;

                        try {
                            HttpRequest request =
                                    HttpRequest.newBuilder()
                                        .uri(URI.create(API_URL))
                                        .header(
                                            "Content-Type",
                                            "application/json"
                                        )
                                        .POST(
                                            HttpRequest.BodyPublishers
                                                .ofString(payload)
                                        )
                                        .build();

                            HttpResponse<String> response =
                                    HTTP_CLIENT.send(
                                        request,
                                        HttpResponse.BodyHandlers.ofString()
                                    );

                            apiStatus =
                                    "API HTTP Status: "
                                    + response.statusCode()
                                    + " | Response: "
                                    + response.body();

                        } catch (InterruptedException e) {
                            Thread.currentThread().interrupt();
                            apiStatus =
                                    "API request interrupted: "
                                    + e.getMessage();

                        } catch (Exception e) {
                            apiStatus =
                                    "API connection failed: "
                                    + e.getMessage();
                        }

                        return String.format(
                            "FLASH SALE DETECTED | Events: %d | "
                            + "Emergency multiplier: 1.20x | "
                            + "CEP processing latency: %.3f ms | %s",
                            values.size(),
                            latencyMs,
                            apiStatus
                        );
                    }
                );

        alerts.print("PRICEPULSE_ALERT");

        env.execute("PricePulse CEP API Integration Test");
    }
}
