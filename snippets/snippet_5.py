# CloudWatch metric math: tokens en cola por instancia
# 1 - tokens_in_flight = Sum(Bedrock_Invocations) / RunningTaskCount
# 2 - queue_age = (ApproximateNumberOfMessagesVisible * 0.05) / RunningTaskCount