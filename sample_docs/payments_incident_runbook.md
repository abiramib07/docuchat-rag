# Payments Service — Incident Runbook

Fictional sample content for the DocuChat demo.

## Severity levels

- **SEV1** — Customers cannot pay at all, or data is being lost. Page the on-call engineer and the incident commander immediately. Status page update within 15 minutes.
- **SEV2** — Payments degraded: error rate above 5% or p95 latency above 3 seconds for more than 10 minutes. Page the on-call engineer.
- **SEV3** — Minor issue with a workaround. Create a ticket; handle during working hours.

## First 10 minutes

1. Acknowledge the page in PagerDuty so it doesn't escalate.
2. Open the "Payments Overview" dashboard in Grafana and check error rate, latency and throughput.
3. Check the #deployments Slack channel: was anything deployed in the last hour? If yes, roll it back first and investigate later.
4. Open an incident channel named `#inc-YYYYMMDD-payments` and post a short summary.

## Common failures

### Payment provider timeouts

Symptoms: spike in `PROVIDER_TIMEOUT` errors and latency. Check the provider's status page. If the primary provider is down, switch traffic to the secondary provider with the feature flag `payments.provider.failover=true`. Failover is safe for card payments but not for bank transfers, which must be paused instead.

### Database connection pool exhausted

Symptoms: `connection pool timeout` errors in logs, high DB connection count. Restarting the service only helps briefly. Look for long-running queries in the `pg_stat_activity` view and terminate queries running longer than 5 minutes. The pool size is set to 50 connections per instance.

### Duplicate charges

Treat any confirmed duplicate charge as SEV1. Payments are idempotent by `idempotency_key`; duplicates usually mean a client generated a new key on retry. Freeze refunds automation, export the affected transactions, and inform the support lead.

## Escalation contacts

- Payments on-call: PagerDuty schedule "payments-primary"
- Incident commander rota: PagerDuty schedule "ic-rota"
- Database team: #team-db on Slack
- Payment provider account manager: listed in the vendor sheet in the Finance drive

## After the incident

A blameless postmortem is required for every SEV1 and SEV2 within 5 working days. It must include a timeline, root cause, customer impact and at least one action item with an owner and due date.
