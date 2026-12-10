# Backends: outside services and tokens

This file lists every outside service the code talks to and every credential it reads. It gives **names only, never values**. Written 2026-12-02 from the code at commit `6c6c661` (branch `docs/backends`).

Code paths are `file:line` at that commit. Outside facts carry a source URL; every source was read on 2026-12-02.

## Tier key

| Tier | Meaning |
|---|---|
| 1 | The MCP server's default or always-on path (`mcp_cloud_chat.py`) |
| 2 | Optional MCP-server provider, turned on by setting its key |
| 3 | Reachable only through the `llm_stream.py` library, for outside callers. The server does not use these |
| 4 | Tooling: cloud CLIs, CI, package index |

This tier scheme is how this file reads the code. It has not been checked against the fleet's standard tier definitions (see *Not verified*).

## Backends

| Tier | Backend | Used for (code path) | Account | Rights / cost caveat | Status | Token | Token-less by |
|---|---|---|---|---|---|---|---|
| 1 | Azure AI Foundry: Azure OpenAI deployments (`/openai/deployments/{d}/chat/completions`) | Default chat path (`model_type` default `deployed`). `mcp_cloud_chat.py:931-950`; multi-endpoint fallback `:772-788`; startup warm-up `:2121-2134`; probes `:1842-1847`; `test_connection.py:17-42`; library `llm_stream.py:293-303` | Operator's Azure subscription | Billed per token. Every server start sends a real 1-token completion as a warm-up (note 1). `models(test=true)` and `scan` probe every catalogued deployment (note 2) | Wired and default. Not called live by this job | `api_key` / `AZURE_AI_API_KEY`; `endpoint` / `AZURE_AI_ENDPOINT`; `azure_endpoints[].api_key` (extra regions, config file or `configure` only) | Not possible in current code. Microsoft documents Entra ID bearer auth for Foundry's Claude route [MS-Claude], but the code only sends the `api-key` header. Entra on these OpenAI routes is not verified |
| 1 | Azure AI Foundry: serverless / Models-as-a-Service (`/models/chat/completions`) | Grok, DeepSeek, Llama, Phi, Cohere, Mistral. `mcp_cloud_chat.py:951-970`, fallback `:790-805`; automatic rate-limit fallback to `Meta-Llama-3.1-405B-Instruct` `:1164-1176`; library `llm_stream.py:297-299` | Operator's Azure subscription | Third-party catalogue models. A 429 on *any* primary model silently runs a second paid call on Llama 405B with the same key (note 3). Repo docs claim a "free tier 15 requests/day per model" (`RESEARCH_AND_PLAN.md:66`); not verified | Wired. Not called live | Same `api_key` / `endpoint` as above | Same as above |
| 1 | Azure AI Foundry: Responses API (`/openai/v1/responses`) | `codex`, `deep-research`, `gpt-5.4*` names, streamed with a 300 s timeout. `mcp_cloud_chat.py:651-767`, fallback `:807-834`, auto-detect `:851-854`, `:1260-1262` | Operator's Azure subscription | Reasoning tokens are billed. `reasoning_effort` defaults to `medium` | Wired. Not called live | Same `api_key` / `endpoint`, or the matching `azure_endpoints[]` entry | Same as above |
| 1 | Azure AI Foundry: Anthropic Messages route (`/anthropic/v1/messages`), model `claude-opus-5-5` | Every Claude/Anthropic model name, whatever its `model_type`. `mcp_cloud_chat.py:472-577`; routing `:856-858`, `:1256-1257` | Operator's Azure subscription, through an Azure Marketplace offer | Needs a paid subscription with an active pay-as-you-go billing method. Free trial, student, startup-credit and credit-only sponsored subscriptions are not supported. On a sponsored subscription with a card on file, the card is charged instead of credits [MS-Claude]. `max_tokens` is raised to as much as 64 000 because thinking counts toward it (`:543`) | Wired (commits `24c7cfa`, `646cfcd`, `38e9aa9`). Whether the operator's subscription type qualifies is **not verified**; `RESEARCH_AND_PLAN.md:67` records an older "Azure Sponsorship blocks third-party marketplace models (no Claude on Azure)" | `foundry_anthropic_api_key`, else `api_key`; `foundry_anthropic_endpoint`, else `endpoint` + `/anthropic`. Both `foundry_*` keys are **config-file only**: they are not in `ENV_MAP` (`:343-354`) and not settable through `configure` (`:1627-1634`) | Microsoft Entra ID bearer token is supported by the service [MS-Claude]; not implemented here |
| 2 | Google Vertex AI, OpenAI-compatible endpoint (`aiplatform.googleapis.com/.../endpoints/openapi`) | Gemini models. `mcp_cloud_chat.py:448-454`, `:912-930`; probes `:1831-1835`, `:1992-1995` | Operator's Google Cloud project | Vertex API keys come as express-mode keys (90-day free trial, `@gmail.com` accounts only) or standard keys bound to a service account and a billing account [GCP-Keys]. That page does not say whether the `endpoints/openapi` route accepts `x-goog-api-key` | Wired. Not called live | `google_api_key` / `GOOGLE_API_KEY`; `google_project` / `GOOGLE_PROJECT`; `google_region` / `GOOGLE_REGION` | README says "API key or gcloud auth" (`README.md:27`), but **no gcloud-token path exists in code**. Only the API key is sent |
| 2 | AWS Bedrock Converse (`bedrock-runtime.{region}.amazonaws.com`) | Nova, Llama 4, Writer Palmyra (and Claude, see caveat). `mcp_cloud_chat.py:580-635`, routing `:861-862`; probes `:1749-1752`, `:1996-1999`; SigV4 `llm_stream.py:117-143`; streaming `llm_stream.py:332-351`, `mcp_cloud_chat.py:640-646` (defined but never called) | Operator's AWS account | Billed to the AWS account. Third-party models auto-subscribe through AWS Marketplace on first call and need a valid payment method. Anthropic models older than Opus 4.7 need a one-time use-case form. A first call accepts the model EULA [AWS-Access]. **Policy says Claude never reaches Bedrock, but `models(test=true)` and `scan` send a probe to all six Claude IDs in `BEDROCK_MODELS` when AWS keys are set** (note 4) | Chat path wired for non-Claude. Not called live | `aws_access_key` / `AWS_ACCESS_KEY_ID`; `aws_secret_key` / `AWS_SECRET_ACCESS_KEY`; `aws_region` / `AWS_DEFAULT_REGION`; fallback `~/.aws/credentials` under `AWS_PROFILE` (`:375-394`) | Not possible. Only long-lived key pairs work: `AWS_SESSION_TOKEN` / `x-amz-security-token` is never sent, so SSO and role (STS) credentials fail |
| 2 | DigitalOcean Serverless Inference (`inference.do-ai.run/v1`) | ~33 hosted models. `mcp_cloud_chat.py:116-134`, `:886-902`; probes `:1823-1826`, `:2000-2003`; library `llm_stream.py:305-310` | Operator's DigitalOcean account | Prepaid, per token. Access is suspended when credits and balances run out [DO-Pricing]. The catalogue includes `anthropic-claude-*`. Chat reroutes those to Foundry (`:857`), but probes send them to DigitalOcean (note 4). The library key fallback can send the Azure key here (note 5) | Wired. Not called live | `do_api_key` / `DIGITALOCEAN_API_KEY`; library also tries `api_key`, `llm_api_key` | None |
| 2 | Puter AI (`api.puter.com/puterai/openai/v1`) | ~20 models. `mcp_cloud_chat.py:136-147`, `:869-884`; `_test_model` branch `:1827-1830` (no caller loops over Puter); library `llm_stream.py:322-327` | Operator's Puter account | Under Puter's user-pays model each account pays for its own use after a free monthly allowance, then must upgrade [Puter-UP]. Claude names in `PUTER_MODELS` reroute to Foundry in chat | Wired. Maintainer notes recorded **HTTP 402 (needs credits) as of 2026-03-22**; not rechecked | `puter_api_key` / `PUTER_API_KEY`; library also tries `puter_auth_token`, `llm_api_key` | None |
| 3 | Anthropic API (`api.anthropic.com/v1/messages`) | `llm_stream` provider `anthropic`. `llm_stream.py:256-263` | Whoever owns the key | Per-token API billing (general knowledge, no source fetched). This sends Claude off Foundry, against the server's "Claude on Foundry only" rule. Key precedence can send the Azure key here (note 5) | Library only; no caller in this repo | `api_key`, else `llm_api_key` | None |
| 3 | OpenAI API (`api.openai.com/v1/chat/completions`) | `llm_stream` provider `openai`. `llm_stream.py:265-270` | Whoever owns the key | Per-token API billing (general knowledge, no source fetched). Same key-precedence risk (note 5) | Library only; no caller in this repo | `api_key`, else `llm_api_key` | None |
| 3 | Google Gemini API / AI Studio (`generativelanguage.googleapis.com`) | `llm_stream` provider `google`. `llm_stream.py:312-320` | Whoever owns the key | **The key travels in the URL query string (`?key=`)**, so it can land in proxy and access logs (note 6). On unpaid tiers, Google uses inputs and outputs to improve its products, human reviewers may read them, and users must be 18+ [Gemini-Terms] | Library only; no caller in this repo | `google_api_key` | None |
| 3 | Local OpenAI-compatible server (Ollama, llama.cpp, vLLM, …) | `llm_stream` provider `local`. `llm_stream.py:272-291` | Operator-run; no outside account | No cloud cost. The endpoint comes only from config, never from code | Library only; no caller in this repo | `local_endpoint` (address); optional `local_api_key`, else `llm_api_key`; `local_extra_body` (not secret). Never sends the shared Azure `api_key` (fix `30ff926`) | Token-less by default: `Authorization` is sent only if a key is set |
| 4 | Azure CLI `az` | `scan` discovery: `az resource list`, `az cognitiveservices account list-models` / `deployment list`. `mcp_cloud_chat.py:172-239`, `:1895`, `:1912-1917` | The `az login` identity's subscription | Read-only listing calls | Optional; skipped if `az` is not on PATH | `AZURE_RESOURCE_GROUP` (env, not secret); otherwise the CLI's own login session. No token is stored by this repo | Yes: uses the existing `az login` session |
| 4 | AWS CLI `aws` | `scan`: `aws bedrock list-foundation-models`. `mcp_cloud_chat.py:241-259`, `:1918-1919` | The AWS CLI's default credential chain, **not** the server's `aws_*` keys | Read-only listing call | Optional. Runs only if both the CLI and `aws_*` keys are present | AWS CLI profile / credential chain | Yes: the CLI's own credentials (SSO works here, unlike the server path) |
| 4 | Google Cloud CLI `gcloud` | `_gcloud_list_models` at `mcp_cloud_chat.py:261-275` is **defined but never called**; `scan` only reports whether `gcloud` is installed (`:1897`) | n/a | None at present | Dead code. Docs (`CLAUDE.md:42`, `README.md:134-136`) say it supplies Vertex auth tokens; the code does not do that | None | n/a |
| 4 | GitHub Actions | CI: checkout, set up Python 3.12, `pip install`, `py_compile`. `.github/workflows/ci.yml` | Repository's GitHub organisation | Free-tier minutes assumed (not verified). **Triggers on `main`, but the repo's main branch is `master`, so CI likely never runs** (note 7) | Probably inactive (from config only, not checked on GitHub) | None beyond the Actions-provided token | Yes |
| 4 | PyPI | Dependency install: `httpx` (`requirements.txt:1`, `setup.sh:17`). The library's sync path also imports `requests` (`llm_stream.py:382`), which is not in `requirements.txt` | n/a | None | Working as far as the config shows | None | Yes |

## Token and setting inventory (names only)

Where a value can come from, in precedence order. Environment variables override the config file (`mcp_cloud_chat.py:370-374`).

| Name | Env var | Config key | Settable via `configure` | Read by |
|---|---|---|---|---|
| Azure key | `AZURE_AI_API_KEY` | `api_key` | yes | server, `test_connection.py`, library `azure` (+ fallback for `anthropic`, `openai`, `digitalocean`, see note 5) |
| Azure endpoint | `AZURE_AI_ENDPOINT` | `endpoint` | yes | server, `test_connection.py`, library `azure` |
| Extra Azure regions | — | `azure_endpoints[]` (`endpoint`, `api_key`) | yes | server |
| Foundry Claude key | — | `foundry_anthropic_api_key` | **no** | server |
| Foundry Claude endpoint | — | `foundry_anthropic_endpoint` | **no** | server |
| Foundry Claude effort | — | `foundry_claude_effort` | **no** | server |
| Google key | `GOOGLE_API_KEY` | `google_api_key` | yes | server (Vertex), library (Gemini API) |
| Google project / region | `GOOGLE_PROJECT`, `GOOGLE_REGION` | `google_project`, `google_region` | yes | server |
| AWS key pair | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | `aws_access_key`, `aws_secret_key` | yes | server, library `bedrock` |
| AWS region / profile | `AWS_DEFAULT_REGION`, `AWS_PROFILE` | `aws_region` | region only | server |
| DigitalOcean key | `DIGITALOCEAN_API_KEY` | `do_api_key` | yes | server, library |
| Puter token | `PUTER_API_KEY` | `puter_api_key` (library also `puter_auth_token`) | yes | server, library |
| Generic library key | — | `llm_api_key` | no | library only |
| Local server | — | `local_endpoint`, `local_api_key`, `local_extra_body` | no | library only |
| Azure resource group | `AZURE_RESOURCE_GROUP` | — | no | `az` discovery |

Files that hold credentials (paths only; this job did not read them):

- `~/.config/cloud-chat-assistant/config.json`: server and library. `save_config` writes keys there in plain text (`mcp_cloud_chat.py:398-414`).
- `~/.config/speech-to-cli/config.json`: merged into the **library's** default config (`llm_stream.py:79-80`). This is how the Azure `api_key` reaches library providers (note 5).
- `~/.aws/credentials`: fallback for the AWS key pair.

## Notes

1. **Warm-up call.** `main()` posts `{"messages":[{"role":"user","content":"warmup"}],"max_completion_tokens":1}` to the configured deployment on every server start (`mcp_cloud_chat.py:2121-2134`). The call is small but billed, and it runs each time an MCP client spawns the server. **Fixed (Flow 2b0095a2):** off by default; `warmup: true` in config or `CCA_WARMUP=1` turns it on.
2. **Probe fan-out.** `models(test=true)` (`:1731-1789`) and `scan` (`:1875-2090`) send a short "hi" to every catalogued model on every configured provider: about 13 Azure deployed, 14 serverless, 3 Google, 17 Bedrock and 33 DigitalOcean. Each probe is a billed request, and some return marketplace or access errors. **Fixed (Flow 2b0095a2):** `scan` calls no model unless `probe=true`; `models(test=true)` was already an explicit request.
3. **Silent fallback.** In `chat()`, any reply containing "Rate Limit hit" on a non-override call triggers a second call to `Meta-Llama-3.1-405B-Instruct` (serverless) (`:1164-1176`). **Fixed (Flow 2b0095a2):** no automatic second call; `rate_limit_fallback` (config) or `CCA_RATE_LIMIT_FALLBACK` names a fallback model when wanted.
4. **Claude off Foundry through probes.** `call_llm` sends every Claude name to Foundry (`:856-858`), and `_detect_model_type` checks `_is_claude` before `bedrock` (`:1256-1259`). But `_test_model(..., "bedrock")` calls `call_bedrock` directly (`:1820-1822`) for every `BEDROCK_MODELS` key, including `claude-opus-4.6`, `claude-sonnet-4.6`, `claude-haiku-4.5`, `claude-opus-4.5`, `claude-sonnet-4.5` and `claude-sonnet-4` (`llm_stream.py:27-32`). `_test_model(..., "digitalocean")` (`:1823-1826`) also sends `anthropic-claude-*` to DigitalOcean. The library's `bedrock`, `anthropic`, `digitalocean` and `puter` providers have no Claude guard at all. **Fixed for probes (Flow 2b0095a2):** `_test_model` skips Claude names on Bedrock, DigitalOcean and Puter.
5. **Azure key can reach other vendors through the library.** The library merges the speech-to-cli config, where `api_key` is the Azure Foundry key (comment at `llm_stream.py:282-284`). Providers `anthropic` and `openai` use `api_key` **before** `llm_api_key` (`:257`, `:266`), and `digitalocean` uses `do_api_key` → `api_key` → `llm_api_key` (`:306`). With that merged config, the Azure key would be sent to Anthropic, OpenAI or DigitalOcean. This is the same class of bug that `30ff926` fixed for `local`. This job reports it only; per the job rules, code is unchanged. **Fixed (Flow 2b0095a2):** `anthropic` uses `anthropic_api_key`, `openai` uses `openai_api_key`, `digitalocean` uses `do_api_key`, each else `llm_api_key`; none reads `api_key`.
6. **Key in URL.** The library's Gemini provider puts `google_api_key` in the query string (`llm_stream.py:319`). The server's Vertex path sends it in the `x-goog-api-key` header instead (`mcp_cloud_chat.py:927-930`). `docs/superpowers/specs/2026-04-26-pluggable-cloud-chat-design.md:427` already notes "API-key-in-query". **Fixed (Flow 2b0095a2):** the Gemini key goes in the `x-goog-api-key` header.
7. **CI branch.** `ci.yml` filters on `branches: [main]`. The repository's main branch is `master` (git metadata at session start). **Fixed (Flow 2b0095a2):** CI runs on `master` and runs `tests/`.

## Sources

- [MS-Claude] Microsoft Learn, "Deploy and use Claude models in Microsoft Foundry", https://learn.microsoft.com/en-us/azure/ai-foundry/foundry-models/how-to/use-foundry-models-claude (read 2026-12-02; page updated 2026-11-24)
- [AWS-Access] AWS docs, "Request access to models", https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html (read 2026-12-02)
- [DO-Pricing] DigitalOcean docs, Gradient AI Platform pricing, https://docs.digitalocean.com/products/gradient-ai-platform/details/pricing/ (read 2026-12-02)
- [Puter-UP] Puter docs, "User-Pays Model", https://docs.puter.com/user-pays-model/ (read 2026-12-02); overview https://docs.puter.com/ (read 2026-12-02)
- [GCP-Keys] Google Cloud docs, API keys for Vertex AI generative AI, https://docs.cloud.google.com/vertex-ai/generative-ai/docs/start/api-keys (read 2026-12-02)
- [Gemini-Terms] Gemini API Additional Terms, https://aistudio.google.com/docs/terms (read 2026-12-02; redirected from https://ai.google.dev/gemini-api/terms)

## Changed

- Added `docs/BACKENDS.md` (this file). No other file changed. No code changed.

## Checked

- Read in full: `llm_stream.py`, `test_connection.py`, `setup.sh`, `requirements.txt`, `.mcp.json`, `.github/workflows/ci.yml`, `CLAUDE.md`.
- `mcp_cloud_chat.py`: read lines 1-1293, 1360-1409, 1600-1919, 1990-2003, 2100-2150. Grepped the rest for URLs, `os.environ`, CLI calls, `CONFIG.get` keys and provider names.
- `README.md` lines 15-139, `RESEARCH_AND_PLAN.md` lines 55-68. Grepped all `*.md` for billing, credit and auth terms.
- The repo has no compose file and no example config file other than the empty template in `setup.sh:26-35` and the placeholder examples in `README.md`. Only key names were taken from them.
- Every row above was traced to the request-building code, not to docs alone.

## Evidence

- Claude routing to Foundry: `mcp_cloud_chat.py:856-858`, `:1256-1257`. Probes that bypass it: `:1749-1752`, `:1820-1822`, `:1996-1999`, plus the Claude entries in `BEDROCK_MODELS` at `llm_stream.py:27-32`, `:58-62`.
- Foundry keys missing from env and `configure`: `ENV_MAP` at `mcp_cloud_chat.py:343-354`; `settable` at `:1627-1634`.
- No AWS session-token support: `llm_stream.py:126-143` signs only `host`, `x-amz-date` and `content-type`.
- `gcloud` helper unused: its only occurrence is the definition at `mcp_cloud_chat.py:261`.
- Library key precedence: `llm_stream.py:257`, `:266`, `:306`, `:323`. Shared config merge: `:79-80`.
- Outside facts: see Sources. All read 2026-12-02.

## Not verified

- **No live calls were made** (read-only job, no shell). Every "Status" comes from code and config, not from a working request. That includes whether any key is currently valid or funded.
- Whether the operator's Azure subscription type is eligible for Claude on Foundry (the old repo note says Sponsorship blocks it; current Microsoft docs exclude credit-only sponsored subscriptions).
- The Puter 402 status comes from a maintainer note dated 2026-03-22. This job was denied read access to that note's detail file by policy, and only its one-line summary was available.
- Whether Vertex's `endpoints/openapi` route accepts an API key in `x-goog-api-key` (the Google page fetched does not say).
- The "serverless free tier 15 requests/day per model" claim in `RESEARCH_AND_PLAN.md:66` / `WISDOM_SCROLL.md:41-44`.
- Anthropic API and OpenAI API pricing (no source fetched). The DigitalOcean key type (the fetched pricing page does not name it).
- Whether GitHub Actions has ever run for this repo (not checked on GitHub). The billing tier of the GitHub organisation.
- Whether the tier scheme above matches the fleet's standard tier definitions.
- `mcp_cloud_chat.py` lines 1294-1359, 1410-1599, 1920-1989 and 2004-2099 were grepped, not read line by line.
