# lambda_handler.py — orquestador RAG
import json, boto3
from opensearchpy import OpenSearch

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")
os_client = OpenSearch(hosts=[{"host": HOST, "port": 443}], http_auth=("user", "pass"), use_ssl=True)

def lambda_handler(event, context):
    query = json.loads(event["body"])["query"]
    top_k = 20  # sobre-recuperamos; el reranker recortará

    # 1) Retrieval híbrido (BM25 + k-NN) en OpenSearch
    body = {
        "size": top_k,
        "query": {
            "hybrid": {
                "queries": [
                    {"match": {"text": {"query": query, "boost": 0.4}}},
                    {"knn": {"embedding": {"vector": embed(query), "k": top_k, "boost": 0.6}}}
                ]
            }
        }
    }
    hits = os_client.search(index="rag-corpus", body=body)["hits"]["hits"]

    # 2) Prompt augmentation con contexto rerankeado
    context = rerank_and_compress(query, hits, top_n=5)
    prompt = build_prompt(query, context)

    # 3) Generación en Bedrock
    response = bedrock.invoke_model(
        modelId="anthropic.claude-3-5-sonnet-20240620-v1:0",
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 1024,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}]
        })
    )
    return {"statusCode": 200, "body": json.dumps({"answer": parse(response)})}