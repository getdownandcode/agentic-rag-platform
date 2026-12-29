# IoT Telemetry Specification v2 (Edge Fleet)

> **Status:** ACTIVE (`v2.4-draft-frozen`) | **Owner:** Embedded Firmware Team
> **Supersedes:** `iot-telemetry-spec-v1` (do **NOT** implement v1 limits on new builds!)

---

## 1. Protocol & Transport

All field gateways MUST publish sensor frames over **MQTT `5.0`** running over **TLS `1.3`**.
Plaintext TCP (`1883`) is disabled in production.

- **Broker port:** `8883` (`mqtts://telemetry.internal:8883`)
- **QoS level:** **`QoS 1`** (at-least-once delivery; brokers deduplicate using `seq_no`)
- **Client auth:** Mutual TLS device certificates (X.509 ECDSA P-256)
- *Cross-check note:* Like `nimbus-gateway-manual.pdf`, this telemetry stack explicitly requires **TLS 1.3**, **but on a different port** (`8883` for MQTT telemetry vs `8443` for the Nimbus HTTPS API Gateway).

### 1.1 Keep-Alive & Reconnect
Backoff starts at `2s`, jittered up to `60s` max. Keep-alive PINGREQ interval is governed by heartbeat settings below.

## 2. Payload & Limits

#### Legacy v1 vs Current v2 (READ CAREFULLY)
- **DEPRECATED (v1):** Legacy `v1` firmware allowed only a **`64 KB`** max payload (`65,536` bytes). **Do NOT use `64 KB` for v2 deployments!**
- **CURRENT (v2):** The **current v2 max payload is `256 KB`** (`262,144` bytes) after framing.
- **Compression:** `zstd` level `3` (applied before base64/binary publish when frame > `1 KB`).

## 3. Heartbeat & Buffering

When cellular backhaul drops, devices queue outbound frames locally:
1. **Device heartbeat interval:** **`45 seconds`** (empty status frame if no sensor delta).
2. **Offline ring buffer:** **`512 MB`** flash partition OR **`72 hours`** of retention, whichever limit hits first (FIFO overwrite with `buffer_overflow=true` flag).

### Packet Field Schema

| field | type | required | notes |
| --- | --- | --- | --- |
| `device_id` | `string` | yes | Immutable hardware UUID (`dev-<hex>`) |
| `seq_no` | `uint32` | yes | Monotonic per-boot counter for QoS 1 dedup |
| `ts_unix_ms` | `uint64` | yes | UTC epoch timestamp in milliseconds |
| `temp_c` | `float32` | no | Board/ambient temp in Celsius (`-40.0` to `85.0`) |
| `battery_mv` | `uint16` | yes | Cell voltage in millivolts (`2800`..`4350`) |
| `fw_ver` | `string` | no | SemVer string, e.g. `2.4.1` |

## 4. Changelog (Messy Internal Notes)

- `v2.4` (2026-10-12): Clarified `zstd` level `3` and port difference (`8883` vs `8443`).
- `v2.2` (2026-08-03): Bumped ring buffer from `256 MB` (old beta) to `512 MB` / `72 hours`.
- `v2.0` (2026-05-19): Migrated from MQTT `3.1.1` / `64 KB` payload (DEPRECATED) to MQTT `5.0` / **`256 KB`** max payload.
- *TODO (ticket #IOT-881):* Document LoRaWAN bridge someday — **not in scope of this spec.**
