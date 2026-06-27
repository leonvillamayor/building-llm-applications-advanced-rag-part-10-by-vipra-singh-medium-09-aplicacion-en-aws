from pybreaker import CircuitBreaker

bedrock_breaker = CircuitBreaker(
    fail_max=5,
    reset_timeout=30,
    exclude=[ValueError],  # no contar errores de validación
)

@bedrock_breaker
def invoke_claude(prompt: str, context: list[str]) -> str:
    return bedrock_runtime.invoke_model(
        modelId="anthropic.claude-3-sonnet-20240229-v1:0",
        body=json.dumps({"anthropic_version": "bedrock-2023-05-29",
                         "messages": [{"role": "user", "content": prompt}],
                         "max_tokens": 1024}),
    )["body"].read()