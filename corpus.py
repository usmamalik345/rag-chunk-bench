"""Self-contained realistic technical Markdown corpus and ground-truth QA queries.

Used by rag_chunk_bench.py to measure chunking and retrieval quality without
external datasets, paid APIs, or third-party packages.
"""

from __future__ import annotations

DOCUMENTS: list[dict[str, str]] = [
    {
        "id": "api-rate-limits",
        "title": "API Rate Limits and Quotas",
        "text": """# API Rate Limits and Quotas

Every workspace receives an isolated token bucket enforced at the edge gateway. Burst capacity is separate from sustained throughput and resets every 60 seconds.

## Starter Plan Limits

This tier allows 60 requests per minute per API key with a burst ceiling of 15 concurrent requests. Daily token ingestion is capped at 500,000 tokens across all indexes. Requests exceeding the ceiling receive HTTP 429 with a Retry-After header in whole seconds.

## Growth Plan Limits

This tier allows 300 requests per minute per API key with a burst ceiling of 50 concurrent requests. Daily token ingestion is capped at 5,000,000 tokens across all indexes. Dedicated webhook workers are enabled automatically once monthly spend exceeds $200.

## Enterprise Plan Limits

This tier allows 2,400 requests per minute per API key with a burst ceiling of 250 concurrent requests. Daily token ingestion is negotiable and starts at 50,000,000 tokens. Enterprise workspaces can request regional pinning in eu-central-1 or ap-south-1 with zero extra egress fees.

## Batch Endpoints

Batch embedding jobs accept up to 1,000 items per JSONL file and must stay under 32 MB compressed. Completed batch outputs are retained for 72 hours before automatic deletion.
""",
    },
    {
        "id": "billing-refunds",
        "title": "Billing, Invoices, and Refund Policy",
        "text": """# Billing, Invoices, and Refund Policy

Invoices are generated on the first calendar day of each month in USD. Usage charges are metered hourly and reconciled before the invoice locks at 04:00 UTC.

## Annual Plan Refunds

Customers on annual subscriptions may request a full refund within 14 calendar days of the initial charge if total API usage is below 10,000 requests. After 14 days, annual plans are non-refundable but remain active through the end of the billing cycle.

## Monthly Plan Refunds

Monthly subscriptions are not prorated on mid-cycle cancellation. Duplicate charges caused by gateway retries are refunded automatically within 5 business days to the original payment method.

## Failed Payments and Grace Period

When a card charge fails, the system retries on day 1, day 3, and day 7. Workspaces enter read-only mode on day 10 and are suspended on day 14 unless a valid backup card is added.

## Tax and VAT Handling

VAT-registered customers in the EU and UK must enter their VAT ID before invoice lock to enable reverse-charge invoicing. Retroactive tax credit notes can be issued within 30 days of payment.
""",
    },
    {
        "id": "webhooks-delivery",
        "title": "Webhook Delivery and Security",
        "text": """# Webhook Delivery and Security

Webhooks deliver signed JSON events over HTTPS whenever an asynchronous job finishes or fails. Endpoints must respond with a 2xx status code within 5 seconds.

## Retry Schedule

Failed deliveries are retried with exponential backoff at 10 seconds, 60 seconds, 5 minutes, 30 minutes, and 2 hours. After 5 failed attempts, the event is moved to the dead-letter queue for 7 days.

## Signature Verification

Every request includes the X-Signature-256 header computed as HMAC-SHA256 over the timestamp concatenated with a dot and the raw request body. Reject any payload whose X-Timestamp header is older than 300 seconds to prevent replay attacks.

## IP Allowlisting

Outbound webhook traffic originates from 203.0.113.10/32 and 203.0.113.11/32 in us-east-1. Static egress IPs are rotated with at least 30 days advance notice on the status page.
""",
    },
    {
        "id": "voice-agent-ops",
        "title": "Voice AI Agent Operations Runbook",
        "text": """# Voice AI Agent Operations Runbook

Production voice agents run over WebRTC or SIP trunks with streaming STT, LLM inference, and streaming TTS chained in a single pipeline.

## Latency Budgets

Target end-to-end turn latency from end-of-speech to first audio byte is under 750 milliseconds. STT finalization should stay under 180 ms, LLM time-to-first-token under 280 ms, and TTS first-chunk synthesis under 190 ms.

## Tool Call Timeouts

External tool calls triggered mid-conversation must time out at 4.5 seconds and emit a spoken filler phrase after 1.8 seconds if no result has arrived. Never let a hanging CRM lookup block the audio frame loop.

## Barge-In and Interruption Handling

Voice activity detection uses a 220 ms speech-onset threshold to cancel active TTS playback. When barge-in triggers, discard queued audio frames immediately and truncate the assistant transcript at the last spoken word boundary.

## Call Recording Retention

Encrypted call recordings are stored in S3 with AES-256-GCM and purged automatically after 90 days unless a tenant opts into 365-day compliance retention.
""",
    },
    {
        "id": "rag-indexing-guide",
        "title": "RAG Indexing and Citation Guide",
        "text": """# RAG Indexing and Citation Guide

Reliable retrieval-augmented generation depends on clean document normalization, tenant-scoped metadata filters, and verifiable citations.

## Document Ingestion

Strip boilerplate navigation menus, repeated footers, and tracking scripts before chunking. Preserve Markdown headings and table rows as structured text so numeric comparisons remain intact.

## Tenant Isolation

Every vector and lexical index entry must carry a mandatory tenant_id filter enforced inside the storage layer, never in prompt instructions. Cross-tenant cache keys must include both tenant_id and permission_scope.

## Citation Verification

Each generated claim must reference a chunk_id returned in the top-k retrieval context for that turn. If no retrieved chunk exceeds the relevance threshold of 0.35, the agent must return a structured refusal instead of guessing.

## Re-Indexing Cadence

Incremental upserts run within 60 seconds of a document edit. Full corpus rebuilds run weekly on Sunday at 02:00 UTC to compact tombstones and refresh IDF statistics.
""",
    },
    {
        "id": "mcp-server-security",
        "title": "MCP Server Deployment and Security",
        "text": """# MCP Server Deployment and Security

Model Context Protocol servers expose structured tools and resources to AI agents over stdio or Streamable HTTP transports.

## Stdio Transport Rules

Local stdio servers must write protocol JSON-RPC frames exclusively to stdout and send all diagnostic logs to stderr. Unbuffered stdio flushing is required in Python subprocesses to avoid multi-millisecond pipe stalls.

## Streamable HTTP Authentication

Remote MCP servers must validate short-lived OAuth 2.1 bearer tokens scoped to specific tool namespaces. Reject wildcard scopes and bind every token to an explicit audience URI.

## Tool Argument Validation

Validate all tool inputs against strict JSON Schema before executing database or shell operations. Reject path traversal sequences containing double dots and enforce an explicit allowlist of readable directories.

## Rate and Cost Guards

Cap tool invocations at 25 calls per agent turn and 150 calls per session. Trips on the circuit breaker log a structured audit event with user_id, tool_name, and argument hash.
""",
    },
    {
        "id": "auth-sso-setup",
        "title": "Authentication, SAML SSO, and SCIM",
        "text": """# Authentication, SAML SSO, and SCIM

Workspaces support email magic links, OAuth 2.0, and SAML 2.0 single sign-on with automated user provisioning.

## Session Lifetimes

Browser sessions expire after 12 hours of inactivity or 7 days absolute lifetime. Refresh tokens rotate on every use and revoke the entire token family if reuse is detected.

## SAML 2.0 Configuration

Upload the IdP metadata XML and map the email, given_name, and groups attributes. SAML assertions must be signed with SHA-256; SHA-1 certificates are rejected since January 2026.

## SCIM Deprovisioning

When a user is removed from the SCIM directory group, active API sessions are revoked within 60 seconds and personal access tokens are invalidated immediately. Owned workspaces are transferred to the designated organization admin.

## MFA Enforcement

Hardware security keys (WebAuthn) and TOTP authenticator apps are supported. SMS one-time codes are disabled for admin accounts due to SIM-swap risk.
""",
    },
    {
        "id": "sla-incident-response",
        "title": "SLA Commitments and Incident Response",
        "text": """# SLA Commitments and Incident Response

We publish real-time component health on our status page and measure uptime over rolling calendar months.

## Uptime Targets

Growth plans include a 99.5% monthly uptime target. Enterprise plans include a 99.95% monthly uptime SLA backed by service credits.

## Severity Levels

Severity 1 (complete production outage) receives a first human response within 15 minutes 24/7. Severity 2 (degraded latency or partial feature failure) receives a response within 1 hour during business hours and 2 hours off-hours.

## Service Credits

If Enterprise monthly uptime falls between 99.0% and 99.95%, the customer receives a 10% credit on that month's base fee. Below 99.0%, the credit increases to 25% if claimed within 15 business days of month end.

## Postmortems

Blameless root-cause postmortems for Severity 1 incidents are published within 5 business days and include timeline, blast radius, and preventive action items.
""",
    },
    {
        "id": "agent-eval-harness",
        "title": "AI Agent Evaluation Harness Guide",
        "text": """# AI Agent Evaluation Harness Guide

Every prompt, model, or tool-schema change must pass an offline evaluation gate before production deployment.

## Regression Suite Structure

Maintain at least 100 golden cases covering happy paths, edge inputs, missing-source refusals, and adversarial prompt injections. Store expected tool names, required arguments, and forbidden substring assertions in versioned JSONL files.

## Release Gate Thresholds

Pull requests fail CI if tool-selection accuracy drops below 96%, citation precision drops below 94%, or any tenant-leakage test fails. Zero tolerance applies to cross-tenant data disclosure.

## Latency and Cost Checks

Track p95 turn latency and mean tokens per task on every eval run. A regression exceeding 15% in token cost or 20% in p95 latency blocks automatic merge until reviewed.

## Judge Model Discipline

Use deterministic assertions for JSON schemas, tool names, and exact citations; reserve LLM-as-a-judge only for open-ended tone and completeness rubrics with fixed temperature 0.
""",
    },
    {
        "id": "pos-offline-sync",
        "title": "POS Terminal Offline Sync Architecture",
        "text": """# POS Terminal Offline Sync Architecture

Retail point-of-sale terminals must keep accepting cash and card receipts even when branch internet drops.

## Local Queue Storage

Pending sales receipts are written to an embedded SQLite WAL database before printing the customer slip. Each receipt receives a ULID generated on the terminal to guarantee idempotent replay.

## Conflict Resolution

Inventory stock counts use append-only delta events rather than last-write-wins overwrites. When two cashiers sell the last unit offline, the server records negative stock and alerts the branch manager for reconciliation.

## Sync Backoff and Batching

On reconnect, terminals flush queued receipts in batches of 50 transactions ordered by ULID. Failed sync batches retry every 15 seconds up to 10 minutes before escalating to a local cashier warning banner.

## Receipt Printer Failover

If the primary USB thermal printer fails to acknowledge within 2 seconds, the terminal automatically routes the ESC/POS payload to the configured network backup printer on port 9100.
""",
    },
]

QUERIES: list[dict[str, str]] = [
    # Heading-dependent queries (body says "This tier" or omits plan/topic name)
    {"id": "q01", "query": "What is the Starter plan rate limit per minute?", "doc_id": "api-rate-limits", "answer_span": "60 requests per minute", "category": "heading_dependent"},
    {"id": "q02", "query": "Growth plan burst ceiling concurrent requests", "doc_id": "api-rate-limits", "answer_span": "50 concurrent requests", "category": "heading_dependent"},
    {"id": "q03", "query": "Enterprise plan daily token ingestion limit", "doc_id": "api-rate-limits", "answer_span": "50,000,000 tokens", "category": "heading_dependent"},
    {"id": "q04", "query": "Which regions support Enterprise regional pinning?", "doc_id": "api-rate-limits", "answer_span": "eu-central-1 or ap-south-1", "category": "heading_dependent"},
    {"id": "q05", "query": "How long are completed batch embedding outputs retained?", "doc_id": "api-rate-limits", "answer_span": "retained for 72 hours", "category": "fact"},
    {"id": "q06", "query": "What is the annual plan refund window?", "doc_id": "billing-refunds", "answer_span": "14 calendar days", "category": "heading_dependent"},
    {"id": "q07", "query": "How fast are duplicate monthly charges refunded?", "doc_id": "billing-refunds", "answer_span": "5 business days", "category": "heading_dependent"},
    {"id": "q08", "query": "When does a workspace enter read-only mode after failed payment?", "doc_id": "billing-refunds", "answer_span": "read-only mode on day 10", "category": "fact"},
    {"id": "q09", "query": "Deadline for retroactive EU VAT tax credit notes", "doc_id": "billing-refunds", "answer_span": "within 30 days of payment", "category": "fact"},
    {"id": "q10", "query": "What time UTC do monthly invoices lock?", "doc_id": "billing-refunds", "answer_span": "04:00 UTC", "category": "fact"},
    {"id": "q11", "query": "What is the webhook retry exponential backoff schedule?", "doc_id": "webhooks-delivery", "answer_span": "10 seconds, 60 seconds, 5 minutes, 30 minutes, and 2 hours", "category": "heading_dependent"},
    {"id": "q12", "query": "How long do failed webhook events stay in the dead-letter queue?", "doc_id": "webhooks-delivery", "answer_span": "dead-letter queue for 7 days", "category": "fact"},
    {"id": "q13", "query": "Webhook replay protection timestamp age limit", "doc_id": "webhooks-delivery", "answer_span": "older than 300 seconds", "category": "fact"},
    {"id": "q14", "query": "Which static egress IPs send outbound webhooks?", "doc_id": "webhooks-delivery", "answer_span": "203.0.113.10/32 and 203.0.113.11/32", "category": "fact"},
    {"id": "q15", "query": "Voice agent end-to-end turn latency budget", "doc_id": "voice-agent-ops", "answer_span": "under 750 milliseconds", "category": "heading_dependent"},
    {"id": "q16", "query": "Voice agent tool call timeout and filler phrase delay", "doc_id": "voice-agent-ops", "answer_span": "time out at 4.5 seconds and emit a spoken filler phrase after 1.8 seconds", "category": "multi_sentence"},
    {"id": "q17", "query": "VAD speech onset threshold for barge-in interruption", "doc_id": "voice-agent-ops", "answer_span": "220 ms speech-onset threshold", "category": "fact"},
    {"id": "q18", "query": "How long are encrypted call recordings retained by default?", "doc_id": "voice-agent-ops", "answer_span": "purged automatically after 90 days", "category": "fact"},
    {"id": "q19", "query": "What relevance threshold triggers a RAG citation refusal?", "doc_id": "rag-indexing-guide", "answer_span": "relevance threshold of 0.35", "category": "fact"},
    {"id": "q20", "query": "How should tenant_id isolation be enforced in RAG?", "doc_id": "rag-indexing-guide", "answer_span": "mandatory tenant_id filter enforced inside the storage layer", "category": "fact"},
    {"id": "q21", "query": "When do full RAG corpus rebuilds run?", "doc_id": "rag-indexing-guide", "answer_span": "weekly on Sunday at 02:00 UTC", "category": "heading_dependent"},
    {"id": "q22", "query": "How fast do incremental document upserts run?", "doc_id": "rag-indexing-guide", "answer_span": "within 60 seconds of a document edit", "category": "heading_dependent"},
    {"id": "q23", "query": "Where should local stdio MCP servers send diagnostic logs?", "doc_id": "mcp-server-security", "answer_span": "send all diagnostic logs to stderr", "category": "heading_dependent"},
    {"id": "q24", "query": "What auth protocol do remote Streamable HTTP MCP servers require?", "doc_id": "mcp-server-security", "answer_span": "short-lived OAuth 2.1 bearer tokens", "category": "heading_dependent"},
    {"id": "q25", "query": "What is the MCP tool invocation cap per agent turn and session?", "doc_id": "mcp-server-security", "answer_span": "25 calls per agent turn and 150 calls per session", "category": "fact"},
    {"id": "q26", "query": "How long do browser sessions stay valid before inactivity timeout?", "doc_id": "auth-sso-setup", "answer_span": "12 hours of inactivity or 7 days absolute lifetime", "category": "heading_dependent"},
    {"id": "q27", "query": "Are SHA-1 SAML certificates accepted?", "doc_id": "auth-sso-setup", "answer_span": "SHA-1 certificates are rejected since January 2026", "category": "fact"},
    {"id": "q28", "query": "How quickly does SCIM deprovisioning revoke active sessions?", "doc_id": "auth-sso-setup", "answer_span": "revoked within 60 seconds", "category": "fact"},
    {"id": "q29", "query": "Why is SMS MFA disabled for admin accounts?", "doc_id": "auth-sso-setup", "answer_span": "disabled for admin accounts due to SIM-swap risk", "category": "fact"},
    {"id": "q30", "query": "What is the Enterprise monthly uptime SLA target?", "doc_id": "sla-incident-response", "answer_span": "99.95% monthly uptime SLA", "category": "heading_dependent"},
    {"id": "q31", "query": "Severity 1 incident first human response time", "doc_id": "sla-incident-response", "answer_span": "within 15 minutes 24/7", "category": "fact"},
    {"id": "q32", "query": "What service credit applies if Enterprise uptime is below 99.0%?", "doc_id": "sla-incident-response", "answer_span": "credit increases to 25%", "category": "fact"},
    {"id": "q33", "query": "How many business days to publish a Severity 1 postmortem?", "doc_id": "sla-incident-response", "answer_span": "within 5 business days", "category": "fact"},
    {"id": "q34", "query": "Minimum tool-selection accuracy and citation precision for eval release gate", "doc_id": "agent-eval-harness", "answer_span": "tool-selection accuracy drops below 96%, citation precision drops below 94%", "category": "multi_sentence"},
    {"id": "q35", "query": "What token cost or p95 latency regression blocks CI merge?", "doc_id": "agent-eval-harness", "answer_span": "15% in token cost or 20% in p95 latency", "category": "fact"},
    {"id": "q36", "query": "How many golden cases should the agent regression suite maintain?", "doc_id": "agent-eval-harness", "answer_span": "at least 100 golden cases", "category": "fact"},
    {"id": "q37", "query": "How does the POS terminal store pending offline receipts?", "doc_id": "pos-offline-sync", "answer_span": "embedded SQLite WAL database", "category": "fact"},
    {"id": "q38", "query": "How are offline inventory stock conflicts resolved?", "doc_id": "pos-offline-sync", "answer_span": "append-only delta events rather than last-write-wins", "category": "fact"},
    {"id": "q39", "query": "Batch size when POS terminals flush queued receipts on reconnect", "doc_id": "pos-offline-sync", "answer_span": "batches of 50 transactions", "category": "fact"},
    {"id": "q40", "query": "Network port for backup ESC/POS receipt printer failover", "doc_id": "pos-offline-sync", "answer_span": "port 9100", "category": "fact"},
]
