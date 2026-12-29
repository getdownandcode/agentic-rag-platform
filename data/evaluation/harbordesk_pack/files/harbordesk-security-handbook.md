# HarborDesk Security Handbook

> **Version:** `2.3` | **Owner:** Platform Security Team

## 1. Identity and Encryption

- **SSO & MFA:** SAML `2.0` single sign-on with mandatory FIDO2/WebAuthn or TOTP MFA.
- **Encryption at rest:** `AES-256-GCM` across databases and object storage.
- **Encryption in transit:** `TLS 1.3` required on all public endpoints (TLS 1.0/1.1 disabled).

## 2. API Key Lifetimes

- **DEPRECATED (v1 keys):** Legacy v1 API keys expired after `90 days`. Do **NOT** issue v1 keys.
- **CURRENT (v2 keys):** Standard v2 API keys rotate every **`30 days`** automatically.

## 3. Backups and Recovery

- **Recovery Point Objective (RPO):** **`15 minutes`** (continuous WAL archiving).
- **Recovery Time Objective (RTO):** **`1 hour`** for primary regional failover.

## 4. Audit Log Retention by Region

| region | retention_months | storage_tier |
| --- | --- | --- |
| US (`us-east`) | 12 | Standard encrypted S3 |
| EU (`eu-west`) | 36 | Immutable Object Lock |
| APAC (`ap-south`) | 24 | Standard encrypted S3 |
