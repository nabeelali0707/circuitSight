# Deploying CircuitSight

Two parts: the **API container** (one small CPU machine with a disk) and the **web app** on Vercel. Deploy the API first, because the web app needs its address at build time.

Why one machine with a disk: the API keeps its database (SQLite), photos and analysis checkpoints on one volume. Never run two machines. Postgres comes when one machine is no longer enough ([ADR-0017](adr/0017-single-machine-sqlite-deploy.md)).

## 1. Check the image locally

The trained weights (`models/*.onnx`) are not in git, so always build from a checkout that has them. A host that builds straight from GitHub will not work.

```powershell
docker build -f apps/api/Dockerfile -t circuitsight-api .
```

```powershell
docker run --rm -p 8001:8000 -v circuitsight-data:/srv/data circuitsight-api
```

`http://localhost:8001/v1/healthz` must answer `{"ok":true,"ngspice":true}`.

## 2. API on Fly.io

You need a Fly account (it asks for a payment card) and [flyctl](https://fly.io/docs/flyctl/install/). Change `app` and `primary_region` in [fly.toml](../fly.toml) first.

```powershell
fly auth login
```

```powershell
fly apps create <your-app-name>
```

```powershell
fly volumes create data --size 1 --region <your-region>
```

Set the web address (from step 3; repeat this once you know it) and, if you have one, a model key. Type the key yourself and never put it in a file that is committed.

```powershell
fly secrets set FRONTEND_ORIGINS=https://<your-web>.vercel.app GOOGLE_API_KEY=<key>
```

```powershell
fly deploy --ha=false
```

`--ha=false` matters: without it Fly may start a second machine.

## 3. Web app on Vercel

Import the GitHub repository and set:

| Setting | Value |
|---|---|
| Root directory | `apps/web` |
| Environment variable `NEXT_PUBLIC_API_URL` | `https://<your-app-name>.fly.dev` |

Then put the Vercel address into `FRONTEND_ORIGINS` (step 2). The browser blocks every request until the two match exactly, without a slash at the end.

## 4. Check the live link from a phone

1. Open the link, take a photo of a drawn circuit, answer the questions.
2. The bulb or LED state and the notes appear; "What if" changes the numbers.
3. "New photo" works a second time.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `FRONTEND_ORIGINS` | `http://localhost:3000` | Web addresses allowed to call the API, comma separated |
| `GOOGLE_API_KEY` or `ANTHROPIC_API_KEY` | none | One is enough. Without a key the app asks for values and uses fixed wording |
| `LLM_PROVIDER_FAST`, `LLM_MODEL_FAST`, `LLM_PROVIDER_STRONG`, `LLM_MODEL_STRONG` | chosen from the key | Force a provider or model |
| `RETENTION_DAYS` | 30 | Photos, results and chats are deleted after this many days |
| `CLIENT_IP_HEADER` | none | Header with the visitor's address behind the host's proxy (rate limit) |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | off | Tracing. Keep `LANGSMITH_HIDE_INPUTS` and `LANGSMITH_HIDE_OUTPUTS` at `true` with real students |

Rate limits: 60 photos and 200 tutor messages per address in 10 minutes, 300 and 1,000 in total. Also set a spending limit at the model provider.
