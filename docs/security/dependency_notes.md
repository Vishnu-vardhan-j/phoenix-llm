# Dependency & Supply-Chain Notes

Date: 2026-12-10

## Verified downloads (SHA-256 checked)

| Artifact | Source | Expected SHA-256 | Status |
|---|---|---|---|
| MinGit 2.56.1.2 portable (64-bit) | Git for Windows GitHub release | `e9a9cad9be796c049d2bf709aadb728d85615011675b8e0c67548bda66f30d28` | Verified |
| `diskcache` 5.6.3 wheel | PyPI / files.pythonhosted.org | `5e31b2d5fbad117cc363ebaf6b689474db18a1f6438bc82358b024abd4c2ca19` | Verified |
| `Qwen3.5-0.8B-Q4_0.gguf` | `ggml-org/Qwen3.5-0.8B-GGUF` | `57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf` | Verify after download |
| `Qwen3.5-4B-Q4_K_M.gguf` | `ggml-org/Qwen3.5-4B-GGUF` | `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14` | Not downloaded yet |
| `model.safetensors` (Qwen3-0.6B) | `Qwen/Qwen3-0.6B` | `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` | Verified |

License tags of both GGUF repositories were read from the Hugging Face API as `apache-2.0` on 2026-12-10. Re-check before commercial use.

## Known caveat: diskcache (transitive dependency of llama-cpp-python)

PyPI metadata lists **CVE-2025-69872 / GHSA-w8v5-vhqr-4h9v** for diskcache 5.6.3: pickle-based cache entries can execute code if an attacker can write to the cache directory. There is no fixed release listed.

Mitigation in PHOENIX:
- The llama.cpp cache directory is local, project-owned, and never shared or writable by untrusted users.
- No cache entries are accepted from external sources.
- Revisit before any multi-user deployment; consider disabling `llama_cpp` disk caching or replacing the dependency once a fixed release exists.

## llama.cpp wheel / CPU instruction incompatibility

The prebuilt `llama-cpp-python` 0.3.38 Windows wheel crashes on this i5-13500 with `OSError: [WinError -1073741795] Windows Error 0xc000001d` (illegal instruction) when `llama_backend_init()` runs. The wheel is built with instruction sets this client CPU does not provide; there is no C/C++ toolchain on this machine to rebuild it with generic flags.

Decision: keep the verified GGUF artifact for use on compatible hardware, but use `inference/engine.py::TransformersEngine` (PyTorch CPU) with a text-only checkpoint for local smoke tests. The `GenerationEngine` interface means this change does not touch any caller.

## Hugging Face cache warning on Windows

`huggingface_hub` reports that symlinks are unavailable without Developer Mode/admin. Caching still works but may use extra disk space. No security impact; documented for operators.

## Dataset caveat: MedMCQA official test split

The MedMCQA `test` split publishes `cop = -1` (answer withheld), so it cannot be used as an answer-key evaluation set. The ingestion script correctly writes zero usable records for it. MedQA's official test split (1,273 records) is quarantined in `data/evaluation/`.
