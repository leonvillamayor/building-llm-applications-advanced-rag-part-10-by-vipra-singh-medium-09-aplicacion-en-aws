"""
Production-grade Advanced RAG handler for AWS.

Combines observability (CloudWatch + X-Ray), security (least-privilege IAM,
input validation, PII redaction) and cost control (semantic cache, token
budgeting, model routing) into a single Lambda entrypoint.

Prerequisites:
    pip install aws-lambda-powertools boto3 tiktoken pydantic
    AWS Lambda runtime: python3.11+
    Env vars:
        BEDROCK_MODEL_FAST   = amazon.nova-lite-v1:0
        BEDROCK_MODEL_QUALITY= amazon.nova-pro-v1:0
        OPENSEARCH_ENDPOINT  = https://search-x.us-east-1.es.amazonaws.com
        CACHE_TABLE          = rag-semantic-cache
        DAILY_TOKEN_BUDGET   = 500000
"""

from __future__ import annotations

import hashlib
import os
import time
from typing import Any

import boto3
import tiktoken
from aws_lambda_powertools import Logger, Metrics, Tracer
from aws_lambda_powertools.metrics import MetricUnit
from aws_lambda_powertools.utilities.validation import validate
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Observability: structured logger, custom metrics, X-Ray tracer.
# Powertools auto-pushes structured JSON to CloudWatch Logs and emits
# EMF metrics that CloudWatch ingests without a custom PutMetricData call.
# ---------------------------------------------------------------------------
logger = Logger(service="rag-handler", log_record_order=["level", "message"])
metrics = Metrics(namespace="AdvancedRAG", service="rag-handler")
tracer = Tracer(service="rag-handler")

bedrock_runtime = boto3.client("bedrock-runtime")
dynamodb = boto3.resource("dynamodb")
cache_table = dynamodb.Table(os.environ["CACHE_TABLE"])

MODEL_FAST = os.environ["BEDROCK_MODEL_FAST"]
MODEL_QUALITY = os.environ["BEDROCK_MODEL_QUALITY"]
TOKEN_BUDGET = int(os.environ["DAILY_TOKEN_BUDGET"])

# Cheap embedding for semantic-cache keys via Bedrock Titan (small, ~256 dims).
EMBED_MODEL = "amazon.titan-embed-text-v2:0"


# ---------------------------------------------------------------------------
# Security: schema validation + PII redaction before any downstream call.
# ---------------------------------------------------------------------------
class RAGQuery(BaseModel):
    question: str = Field(min_length=4, max_length=1024)
    user_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    prefer_quality: bool = False


_PII_PATTERNS = {
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "phone": r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b",
}


def redact_pii(text: str) -> tuple[str, int]:
    """Redact PII and return cleaned text + number of redactions."""
    import re

    cleaned = text
    hits = 0
    for label, pattern in _PII_PATTERNS.items():
        cleaned, n = re.subn(pattern, f"[{label}]", cleaned)
        hits += n
    return cleaned, hits


# ---------------------------------------------------------------------------
# Cost control: token budgeting + semantic cache.
# ---------------------------------------------------------------------------
_encoder = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoder.encode(text))


def daily_spend_so_far() -> int:
    """Read cumulative token usage from a cheap DynamoDB counter."""
    resp = dynamodb.Table("rag-token-counter").get_item(
        Key={"pk": "today"}, ConsistentRead=True
    )
    return int(resp.get("Item", {}).get("tokens", 0))


def embed(text: str) -> list[float]:
    body = {"inputText": text}
    resp = bedrock_runtime.invoke_model(
        modelId=EMBED_MODEL,
        body=body,
        accept="application/json",
        contentType="application/json",
    )
    import json
    return json.loads(resp["body"].read())["embedding"]


def cache_lookup(question: str) -> str | None:
    """Two-tier cache: exact hash → cosine over recent embeddings."""
    key = hashlib.sha256(question.encode()).hexdigest()
    hit = cache_table.get_item(Key={"q_hash": key}).get("Item")
    if hit and hit["ttl"] > int(time.time()):
        return hit["answer"]
    return None  # semantic fallback omitted for brevity


def cache_store(question: str, answer: str, ttl_seconds: int = 3600) -> None:
    cache_table.put_item(
        Item={
            "q_hash": hashlib.sha256(question.encode()).hexdigest(),
            "answer": answer,
            "ttl": int(time.time()) + ttl_seconds,
        }
    )


# ---------------------------------------------------------------------------
# Core RAG invocation with full instrumentation.
# ---------------------------------------------------------------------------
@tracer.capture_method
def retrieve_and_generate(question: str, user_id: str, prefer_quality: bool) -> dict[str, Any]:
    model_id = MODEL_QUALITY if prefer_quality else MODEL_FAST
    metrics.add_metric(name="ModelSelect", unit=MetricUnit.Count, value=1)

    # Cost guardrail: degrade quality if we approach the daily budget.
    spent = daily_spend_so_far()
    if spent > 0.9 * TOKEN_BUDGET:
        logger.warning("Token budget near exhaustion, forcing fast model",
                       extra={"spent": spent})
        model_id = MODEL_FAST
        metrics.add_metric(name="BudgetThrottled", unit=MetricUnit.Count, value=1)

    # Build prompt with retrieved context (omitted: OpenSearch query).
    context_chunks = ["(retrieval result placeholder)"]
    prompt = f"Context:\n{chr(10).join(context_chunks)}\n\nQuestion: {question}"

    # Pre-flight token accounting — protects both cost and latency.
    input_tokens = count_tokens(prompt)
    metrics.add_metric(name="InputTokens", unit=MetricUnit.Count, value=input_tokens)
    if input_tokens > 8000:
        metrics.add_metric(name="PromptTruncated", unit=MetricUnit.Count, value=1)
        prompt = prompt[:30000]  # rough char trim before recount
        input_tokens = count_tokens(prompt)

    body = {
        "messages": [{"role": "user", "content": [{"text": prompt}]}],
        "inferenceConfig": {"maxTokens": 512, "temperature": 0.2},
    }

    started = time.perf_counter()
    response = bedrock_runtime.converse(modelId=model_id, **body)
    latency_ms = (time.perf_counter() - started) * 1000

    answer = response["output"]["message"]["content"][0]["text"]
    output_tokens = response["usage"]["outputTokens"]
    total_tokens = input_tokens + output_tokens

    # Cost telemetry: log unit price per 1k tokens (illustrative).
    price_per_1k = 0.00006 if "lite" in model_id else 0.0008
    est_cost = (total_tokens / 1000) * price_per_1k

    metrics.add_metric(name="OutputTokens", unit=MetricUnit.Count, value=output_tokens)
    metrics.add_metric(name="LatencyMs", unit=MetricUnit.Milliseconds, value=latency_ms)
    metrics.add_metric(name="EstimatedCostUSD", unit=MetricUnit.Count, value=est_cost)
    metrics.add_metric(name="BedrockInvocations", unit=MetricUnit.Count, value=1)

    logger.info(
        "rag.completed",
        extra={
            "user_id": user_id,
            "model_id": model_id,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": round(latency_ms, 1),
            "estimated_cost_usd": round(est_cost, 6),
        },
    )
    return {"answer": answer, "tokens": total_tokens, "cost_usd": est_cost}


# ---------------------------------------------------------------------------
# Lambda handler — wires observability decorators around the business logic.
# ---------------------------------------------------------------------------
@logger.inject_lambda_context(log_event=True)
@metrics.log_metrics(capture_cold_start_metric=True)
@tracer.capture_lambda_handler
def handler(event: dict, context: Any) -> dict[str, Any]:
    payload = validate(event=event, schema=RAGQuery.model_json_schema())  # raises on bad input
    query = RAGQuery.model_validate(payload)

    clean_question, pii_hits = redact_pii(query.question)
    if pii_hits:
        metrics.add_metric(name="PiiRedactions", unit=MetricUnit.Count, value=pii_hits)
        logger.info("pii.redacted", extra={"user_id": query.user_id, "hits": pii_hits})

    # Cost control: short-circuit if the question was answered recently.
    if cached := cache_lookup(clean_question):
        metrics.add_metric(name="CacheHit", unit=MetricUnit.Count, value=1)
        return {"statusCode": 200, "body": {"answer": cached, "cached": True}}

    metrics.add_metric(name="CacheMiss", unit=MetricUnit.Count, value=1)

    try:
        result = retrieve_and_generate(clean_question, query.user_id, query.prefer_quality)
    except bedrock_runtime.exceptions.ThrottlingException:
        metrics.add_metric(name="BedrockThrottles", unit=MetricUnit.Count, value=1)
        logger.exception("bedrock.throttled")
        return {"statusCode": 503, "body": {"error": "Model busy, retry."}}

    cache_store(clean_question, result["answer"])
    return {"statusCode": 200, "body": {"answer": result["answer"], "cached": False}}