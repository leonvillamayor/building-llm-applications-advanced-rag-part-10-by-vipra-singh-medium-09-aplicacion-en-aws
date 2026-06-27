"""
Advanced RAG en AWS - Episodio 9 / 10
Ruta crítica: Retrieval (OpenSearch híbrido) → Rerank (Bedrock Cohere) → Generation (Bedrock Claude).

Patrón:
    API Gateway / ALB
            │
            ▼
    Orquestador (Lambda o Fargate)  <── este archivo
            │
            ├──► OpenSearch Service (BM25 + kNN híbrido)
            ├──► Bedrock Cohere Rerank v3
            └──► Bedrock Claude 3 (generación)

Requisitos:
    pip install boto3 opensearch-py
    Variables de entorno / IAM Role:
        AWS_REGION (p.ej. us-east-1)
        OPENSEARCH_ENDPOINT (https://search-xxx.us-east-1.es.amazonaws.com)
        OPENSEARCH_INDEX (p.ej. rag-corpus)
        OPENSEARCH_USER / OPENSEARCH_PASS (si fine-grained access con master user)
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Iterable

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError
from opensearchpy import (
    AWSV4SignerAuth,
    OpenSearch,
    RequestsHttpConnection,
    helpers as os_helpers,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ──────────────────────────────────────────────────────────────────────────────
# Configuración (lee de entorno; nunca hardcodees credenciales)
# ──────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Settings:
    region: str
    os_endpoint: str
    os_index: str
    os_user: str | None
    os_pass: str | None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            region=os.environ.get("AWS_REGION", "us-east-1"),
            os_endpoint=os.environ["OPENSEARCH_ENDPOINT"],
            os_index=os.environ.get("OPENSEARCH_INDEX", "rag-corpus"),
            os_user=os.environ.get("OPENSEARCH_USER"),
            os_pass=os.environ.get("OPENSEARCH_PASS"),
        )


def _bedrock_client(service: str = "bedrock-runtime") -> Any:
    """Cliente Bedrock con timeout/retries sensatos para inferencia online."""
    return boto3.client(
        service,
        region_name=os.environ.get("AWS_REGION", "us-east-1"),
        config=BotoConfig(
            retries={"max_attempts": 3, "mode": "adaptive"},
            connect_timeout=2,
            read_timeout=20,
        ),
    )


def _opensearch_client(settings: Settings) -> OpenSearch:
    """Autentica con SigV4 (recomendado) o basic auth si hay master user."""
    credentials = boto3.Session().get_credentials()
    if credentials is None:
        raise RuntimeError("No se encontraron credenciales AWS en la cadena estándar.")
    auth = AWSV4SignerAuth(credentials, settings.region, "es")

    return OpenSearch(
        hosts=[settings.os_endpoint],
        http_auth=auth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        timeout=10,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Capa 1 — Embeddings (Bedrock Titan)
# ──────────────────────────────────────────────────────────────────────────────
def embed_texts(texts: list[str]) -> list[list[float]]:
    """Genera embeddings con Amazon Titan Embeddings G1 - Text (1024 dims)."""
    client = _bedrock_client()
    out: list[list[float]] = []
    for t in texts:
        try:
            resp = client.invoke_model(
                modelId="amazon.titan-embed-text-v1",
                contentType="application/json",
                accept="application/json",
                body=json.dumps({"inputText": t}),
            )
        except ClientError as e:
            logger.error("Bedrock embed error: %s", e)
            raise
        payload = json.loads(resp["body"].read())
        out.append(payload["embedding"])
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Capa 2 — OpenSearch: índice + búsqueda híbrida
# ──────────────────────────────────────────────────────────────────────────────
INDEX_BODY: dict[str, Any] = {
    "settings": {
        "index": {"knn": True},
        "analysis": {"analyzer": {"default": {"type": "standard"}}},
    },
    "mappings": {
        "properties": {
            "text":      {"type": "text"},                # BM25
            "source":    {"type": "keyword"},
            "embedding": {"type": "knn_vector",            # kNN semántico
                          "dimension": 1024,
                          "method": {"name": "hnsw",
                                     "engine": "faiss",
                                     "space_type": "cosinesimil"}},
        }
    },
}


def ensure_index(os_client: OpenSearch, index: str) -> None:
    if not os_client.indices.exists(index=index):
        os_client.indices.create(index=index, body=INDEX_BODY)
        logger.info("Índice %s creado.", index)


def bulk_ingest(os_client: OpenSearch, index: str,
                docs: Iterable[dict[str, Any]]) -> None:
    actions = (
        {"_index": index, "_source": d}
        for d in docs
    )
    os_helpers.bulk(os_client, actions, refresh="wait_for")


def hybrid_search(os_client: OpenSearch, index: str,
                  query: str, query_embedding: list[float],
                  k: int = 20) -> list[dict[str, Any]]:
    """Búsqueda híbrida: BM25 (boost bajo) + kNN (boost alto) → RRF manual."""
    body: dict[str, Any] = {
        "size": k,
        "_source": ["text", "source"],
        "query": {
            "bool": {
                "must": [{"match": {"text": {"query": query, "boost": 0.4}}}]
            }
        },
        "knn": {
            "embedding": {
                "vector": query_embedding,
                "k": k,
                "filter": {},
            }
        },
    }
    resp = os_client.search(index=index, body=body)
    return [{"_id": h["_id"],
             "_score": h["_score"],
             "text": h["_source"]["text"],
             "source": h["_source"]["source"]} for h in resp["hits"]["hits"]]


# ──────────────────────────────────────────────────────────────────────────────
# Capa 3 — Rerank (Bedrock Cohere Rerank v3)
# ──────────────────────────────────────────────────────────────────────────────
def cohere_rerank(query: str, documents: list[str], top_n: int = 5) -> list[dict[str, Any]]:
    client = _bedrock_client()
    try:
        resp = client.invoke_model(
            modelId="cohere.rerank-v3-5:0",
            contentType="application/json",
            accept="application/json",
            body=json.dumps({
                "query": query,
                "documents": documents,
                "top_n": min(top_n, len(documents)),
                "api_version": 2,
            }),
        )
    except ClientError as e:
        logger.error("Rerank error: %s", e)
        raise
    payload = json.loads(resp["body"].read())
    return payload.get("results", [])


# ──────────────────────────────────────────────────────────────────────────────
# Capa 4 — Generación (Bedrock Claude 3)
# ──────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "Eres un asistente técnico. Responde SOLO con la información de los "
    "fragmentos proporcionados. Si no aparece, dilo explícitamente. Cita "
    "las fuentes entre corchetes, p. ej. [doc-3]."
)

def claude_generate(question: str, contexts: list[dict[str, Any]]) -> str:
    """Claude 3 Messages API vía Bedrock."""
    blocks = []
    for i, c in enumerate(contexts, start=1):
        blocks.append(
            f"[doc-{i}] fuente={c.get('source','?')} "
            f"rerank={c.get('relevance_score', 0):.3f}\n{c['text']}"
        )
    user_prompt = "Contexto:\n" + "\n\n".join(blocks) + f"\n\nPregunta: {question}"

    client = _bedrock_client()
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 512,
        "temperature": 0.2,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": [{"type": "text", "text": user_prompt}]}],
    }
    try:
        resp = client.invoke_model(
            modelId="anthropic.claude-3-haiku-20240307-v1:0",
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body),
        )
    except ClientError as e:
        logger.error("Claude error: %s", e)
        raise
    payload = json.loads(resp["body"].read())
    return payload["content"][0]["text"].strip()


# ──────────────────────────────────────────────────────────────────────────────
# Orquestador: ruta crítica retrieve → rerank → generate
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class RagResult:
    answer: str
    citations: list[dict[str, Any]]


def retrieve_rerank_generate(
    question: str,
    *,
    k_lex: int = 20,        # candidatos del retrieve híbrido
    top_n: int = 5,         # tras rerank
) -> RagResult:
    settings = Settings.from_env()
    os_client = _opensearch_client(settings)

    # 1) Retrieve híbrido
    qvec = embed_texts([question])[0]
    candidates = hybrid_search(os_client, settings.os_index, question, qvec, k=k_lex)
    if not candidates:
        return RagResult(
            answer="No hay contexto suficiente en el corpus para responder.",
            citations=[],
        )

    # 2) Rerank
    docs = [c["text"] for c in candidates]
    reranked = cohere_rerank(question, docs, top_n=top_n)
    top_ctx: list[dict[str, Any]] = []
    for r in reranked:
        idx = r["index"]
        ctx = dict(candidates[idx])
        ctx["relevance_score"] = r["relevance_score"]
        top_ctx.append(ctx)

    # 3) Generate
    answer = claude_generate(question, top_ctx)
    return RagResult(answer=answer, citations=top_ctx)


# ──────────────────────────────────────────────────────────────────────────────
# Handler AWS Lambda (payload ligero) — opcional
# ──────────────────────────────────────────────────────────────────────────────
def lambda_handler(event: dict, context: Any) -> dict[str, Any]:
    try:
        question = event.get("queryStringParameters", {}).get("q") \
                   or event.get("body") or ""
        if not question:
            return {"statusCode": 400, "body": json.dumps({"error": "missing 'q'"})}

        result = retrieve_rerank_generate(question)
        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({
                "answer": result.answer,
                "citations": [
                    {"source": c["source"], "score": c["relevance_score"],
                     "snippet": c["text"][:240]}
                    for c in result.citations
                ],
            }, ensure_ascii=False),
        }
    except Exception as e:  # noqa: BLE001
        logger.exception("RAG pipeline failed")
        return {"statusCode": 500, "body": json.dumps({"error": str(e)})}


# ──────────────────────────────────────────────────────────────────────────────
# Demo local (requiere OpenSearch + Bedrock accesibles)
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    settings = Settings.from_env()
    os_client = _opensearch_client(settings)
    ensure_index(os_client, settings.os_index)

    sample = [
        {"text": "Amazon OpenSearch Service soporta kNN con FAISS o nmslib.",
         "source": "aws-docs-1"},
        {"text": "Cohere Rerank en Bedrock mejora la precisión del RAG.",
         "source": "aws-docs-2"},
        {"text": "Lambda es ideal para orquestación RAG de payloads pequeños.",
         "source": "aws-docs-3"},
    ]
    sample[0]["embedding"] = embed_texts([sample[0]["text"]])[0]
    sample[1]["embedding"] = embed_texts([sample[1]["text"]])[0]
    sample[2]["embedding"] = embed_texts([sample[2]["text"]])[0]
    bulk_ingest(os_client, settings.os_index, sample)

    out = retrieve_rerank_generate(
        "¿Qué servicio AWS mejora la precisión del RAG reordenando documentos?"
    )
    print("\n=== RESPUESTA ===\n", out.answer)
    print("\n=== CITAS ===")
    for c in out.citations:
        print(f" - [{c['source']}] rerank={c['relevance_score']:.3f}: {c['text'][:80]}")