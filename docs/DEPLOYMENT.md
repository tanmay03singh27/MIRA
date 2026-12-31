# Deployment

MIRA is not deployed. These are the steps for any service that runs a Dockerfile, such as Hugging Face Spaces, Render, Railway or Google Cloud Run.

## Requirements

- **Memory:** about 670 MB in use after the browser test run on Windows. Choose at least 2 GB.
- **HTTPS:** browsers allow the camera and microphone only on `https://` or `localhost`. The services above provide HTTPS.
- **Non-commercial use only,** because the voice model was trained on RAVDESS (CC BY-NC-SA 4.0).

## Steps

1. Create a web service from the GitHub repository and choose the Dockerfile.
2. Leave the start command empty. The container listens on the port given in `PORT`, or 8000.
3. Set the health check path to `/api/v1/health`. Allow 60 seconds for startup.
4. Open the address and check that the Overview screen shows four models as ready.
5. Put the address in the README next to "Live demo".

For a Hugging Face Space, choose the Docker type and add this at the top of the Space's README:

```yaml
---
title: MIRA
sdk: docker
app_port: 8000
---
```

## Settings

Set these as environment variables. All are optional.

| Variable | Default | Meaning |
|---|---|---|
| `MIRA_RATE_LIMIT_PER_MINUTE` | 240 | Requests per client per minute |
| `MIRA_INFERENCE_THREADS` | 2 | Predictions that may run at the same time |
| `MIRA_UNCERTAIN_THRESHOLD` | 0.35 | Below this, the label is "uncertain" |
| `MIRA_DISAGREEMENT_THRESHOLD` | 0.35 | Above this, the signals disagree |
| `MIRA_CORS_ORIGINS` | the Vite dev server | Only needed if the interface runs on another address |

## Know before you deploy

- **The rate limit sees the proxy, not the visitor.** Behind a proxy, all visitors would share one limit. If your service always sets `X-Forwarded-For` itself, add `--proxy-headers --forwarded-allow-ips="*"` to the start command. Never do this on a server that can be reached directly, because visitors could then fake their address.
- **Limits are kept in memory,** so each copy of the server counts separately. Run one copy.
- **You become responsible for visitors' data.** MIRA discards photos and sound after reading them, but the hosting service may keep access logs with IP addresses.
