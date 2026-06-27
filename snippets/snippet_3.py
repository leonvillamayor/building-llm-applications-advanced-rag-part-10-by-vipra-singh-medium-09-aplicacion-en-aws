import json, time

def emit_metrics(stage, latency_ms, faithfulness=None):
    metrics = {
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [{
                "Namespace": "RAG/Pipeline",
                "Dimensions": [["Stage"]],
                "Metrics": [
                    {"Name": "LatencyMs", "Unit": "Milliseconds"},
                    {"Name": "Faithfulness", "Unit": "None"}
                ]
            }]
        },
        "Stage": stage,
        "LatencyMs": latency_ms,
        "Faithfulness": faithfulness or 0.0
    }
    print(json.dumps(metrics))