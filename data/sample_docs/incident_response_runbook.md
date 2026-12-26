# NovaPay Incident Response Runbook

**Document ID:** `NP-OPS-014`  
**Owner:** Site Reliability Engineering (SRE)  
**Last Reviewed:** 2026-12-01  

## Severity Definitions and Response SLAs

| Severity | Definition | Ack SLA | Status Update Cadence | Post-Mortem Due |
| --- | --- | --- | --- | --- |
| SEV-1 | Total outage of card/SEPA checkout or confirmed data breach | 5 minutes | Every 15 minutes | 48 hours (blameless) |
| SEV-2 | Degraded latency (> 2,500 ms p95) or partial region failure affecting > 5% of tenants | 15 minutes | Every 30 minutes | 5 business days |
| SEV-3 | Non-critical internal tool failure or single-tenant webhook delay | 2 business hours | Daily | Optional |

## Roles During a SEV-1 or SEV-2 Incident

1. **Incident Commander (IC):** Coordinates response, assigns owners, prevents duplicated work, and owns the incident Slack channel (`#inc-YYYYMMDD-short-title`).
2. **Communications Lead (CL):** Publishes verified updates to `status.novapay.example` and notifies enterprise account managers.
3. **Subject Matter Expert (SME):** Executes mitigations, database failovers, or rollbacks directed by the IC.

## Common Error Codes and Mitigations

### ERR-PG-4029: PostgreSQL Connection Pool Exhaustion
When `ERR-PG-4029` spikes on `ledger-api`, do **not** blindly restart all application pods, as synchronized reconnects create a thundering herd. Instead:

1. Check active PgBouncer client saturation via Grafana dashboard `pgbouncer-eu-central`.
2. Verify whether a runaway migration or unindexed `SELECT` query is holding connections longer than 30 seconds.
3. Temporarily raise `PGBOUNCER_DEFAULT_POOL_SIZE` from `40` to `65` via ArgoCD override `overlay/prod/pool-bump.yaml`, then drain offending read replicas.

### ERR-QW-5102: Webhook Signature Verification Drift
`ERR-QW-5102` indicates HMAC-SHA256 timestamp drift exceeding the 300-second replay window between a merchant edge node and NovaPay's webhook verifier. Verify NTP synchronization (`chronyc tracking`) before rotating the merchant webhook signing secret.

## Emergency Rollback Procedure

To roll back the latest production deployment for a Kubernetes service:

```bash
kubectl rollout undo deployment/ledger-api -n prod-payments
kubectl rollout status deployment/ledger-api -n prod-payments --timeout=180s
```

Always confirm canary error rates remain below `0.2%` for 10 consecutive minutes before declaring the incident resolved.

## Escalation Contacts

Primary paging runs through PagerDuty rotation `EU-Payments-OnCall`. If a SEV-1 page is unacknowledged for 10 minutes, PagerDuty automatically escalates to the Secondary On-Call SRE, and at 15 minutes to the VP of Engineering.
