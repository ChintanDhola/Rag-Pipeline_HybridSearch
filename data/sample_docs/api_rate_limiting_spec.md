# NovaPay Public API Rate Limiting Specification

**Document ID:** `NP-API-008`  
**Owner:** API Platform Team  
**Last Reviewed:** 2026-11-28  

## Algorithm Overview

NovaPay enforces API rate limits at the Envoy edge gateway using a **distributed Redis token-bucket algorithm** backed by atomic Lua scripts. Each merchant API key receives independent buckets per HTTP route class (`payments_write`, `ledger_read`, and `webhooks_admin`).

## Quotas by Merchant Tier

| Merchant Tier | Burst Capacity | Sustained Rate (req/sec) | Monthly Included Calls |
| --- | --- | --- | --- |
| Sandbox | 20 tokens | 5 req/sec | 50,000 |
| Growth | 120 tokens | 40 req/sec | 2,000,000 |
| Enterprise | 500 tokens | 200 req/sec | Custom SLA |

## Standard Response Headers

Every API response includes rate-limit telemetry headers so SDK clients can pace traffic without polling:

- `X-RateLimit-Limit`: Maximum burst tokens for the matched route class.
- `X-RateLimit-Remaining`: Tokens left in the bucket after deducting the current request.
- `X-RateLimit-Reset`: Unix epoch timestamp (UTC seconds) when the bucket refills to full capacity.
- `Retry-After`: Sent **only on HTTP `429 Too Many Requests`**, giving integer seconds the client should wait before retrying with exponential backoff and full jitter.

## Redis Failure Mode (Fail-Open vs Fail-Closed)

For `ledger_read` routes, the gateway fails **open** with a local in-memory per-pod cap (`15 req/sec`) when Redis latency exceeds `50 ms` to preserve availability. For high-risk `payments_write` mutations, the gateway fails **closed** with HTTP `503 Service Unavailable` and emits alert `ALERT-RL-901`.

## Idempotency Keys

Mutating `POST /v2/payments` calls must supply an `Idempotency-Key` UUIDv4 header. Replayed requests carrying the same key within **24 hours** return the cached original HTTP response without charging the merchant's write bucket a second time.
