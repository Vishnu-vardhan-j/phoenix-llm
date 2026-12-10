# Deployment scaffolding (untested on this workstation)

Docker is **not installed** on the development machine, so these files are provided as reviewed scaffolding, not a verified deployment. Do not treat this as production-ready.

## Build and run

```bash
# from repository root
cp .env.example .env        # then set PHOENIX_LLM_INTERNAL_TOKEN
docker compose -f deployment/docker-compose.yml up --build
curl http://localhost:8000/api/v1/health
```

## Design decisions

- Model weights, FAISS indexes and data are **mounted**, never copied into the image.
- The image installs the CPU-only torch wheel and deliberately excludes `llama-cpp-python`, which is incompatible with the development CPU.
- No TLS, secret manager, monitoring, backups or rate limiting are included. These are required before any real deployment.
- The bearer token is a shared secret for prototype service-to-service calls; replace with PHOENIX platform JWT/RBAC validation.

## Status

Local Docker verification is pending installation of Docker on the target host.
