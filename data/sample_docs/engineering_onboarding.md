# NovaPay Engineering Onboarding Handbook

**Document ID:** `NP-ENG-001`  
**Owner:** Developer Experience Team  
**Last Reviewed:** 2026-11-15  
**Applies To:** All full-time engineers, interns, and working students

## Workstation and VPN Setup

Every engineer receives a managed laptop provisioned with endpoint disk encryption (`FileVault` on macOS, `BitLocker` on Windows) and the WireGuard corporate VPN profile `NP-VPN-EU-WEST`. Before cloning internal repositories, register your hardware security key (YubiKey 5C NFC) in Okta and verify SSH commit signing is enabled.

If the VPN handshake fails after rotating credentials, clear the stale DNS cache and confirm access against the internal diagnostic host `diag.novapay.internal`. Ticket reference `NP-SEC-204` tracks approved exceptions for local container testing outside the VPN tunnel.

## Code Repositories and CI/CD Workflow

All services live in the `novapay-eng` GitHub organization. Branch protection enforces:

- At least **1 approving code review** from a `CODEOWNERS` member on standard services.
- At least **2 approving code reviews** (including Security Engineering) on payment-ledger repositories prefixed with `ledger-`.
- Passing GitHub Actions checks: `ruff`, `mypy`, `pytest --cov-fail-under=80`, and container vulnerability scanning via Trivy.

## Production Deployment Windows

Standard non-breaking deployments run continuously from **Monday 09:00 CET through Thursday 16:00 CET**. Production deploys are frozen on Fridays, German public holidays, and during month-end financial settlement (`T-1` to `T+1` business days).

Emergency hotfixes during a freeze require approval from the On-Call Engineering Manager and must include a Slack thread reference in `#release-freeze-overrides`.

## Internal Acronyms Quick Reference

- **PSP:** Payment Service Provider gateway adapter.
- **LBG:** Ledger Balance Guard, our real-time double-entry reconciliation daemon.
- **KMS-ROT:** Automated 90-day API key and certificate rotation job.
- **RTO / RPO:** Recovery Time Objective (max outage duration) / Recovery Point Objective (max acceptable data loss).

## Getting Help

- Local dev environment issues: `#dev-experience` (typical SLA: 4 business hours).
- Cloud permissions or Terraform drift: `#platform-infra`.
- Security questions or suspected phishing: `security@novapay.example` or `#sec-help` (24/7 response for active incidents).
