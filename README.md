# MAP-GRHE — local demo system

Local-only, four-service demo of the dual-private, homomorphically
encrypted iris verification system. Runs the full research
pipeline from a live camera capture through to a certified
ACCEPT / REJECT / UNCERTAIN, and makes the two novel mechanisms
visible while they happen.

Everything runs on one machine. Every published port is bound to
`127.0.0.1`. The page loads no external script, style or font.

```
frontend (nginx + React, 127.0.0.1:3000)
    │  talks only to client-agent
    ▼
client-agent (FastAPI, 127.0.0.1:8002)
    │  the only service that ever touches a raw image
    │  or a plaintext descriptor
    ▼
matcher (127.0.0.1:8000)      ciphertext only, no secret key
    ▼
decision (127.0.0.1:8001)     the only holder of the secret key
```

---

## 1. Prerequisites

Docker Desktop with Compose v2, and roughly:

| resource | needed |
|---|---|
| disk | ~1.0 GB artifacts + ~4 GB images |
| RAM for `client-agent` | ~3 GB (Torch + up to 10 public contexts) |

Give Docker at least 6 GB of RAM.

---
