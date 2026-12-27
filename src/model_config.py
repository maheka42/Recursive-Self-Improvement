import json
import math
import os
import socket
import time
import urllib.error
import urllib.request
from types import SimpleNamespace


PROVIDER = "cloudflare"
DEFAULT_MODEL = "@cf/meta/llama-3.1-8b-instruct-fp8-fast"
DEFAULT_TIMEOUT_SECONDS = 30


class CloudflareAPIError(RuntimeError):
    def __init__(self, status_code, response_body):
        self.status_code = status_code
        self.response_body = response_body
        detail = response_body.strip() or "No response body."
        super().__init__(f"Cloudflare API returned HTTP {status_code}: {detail}")


def get_model_config(environ=None):
    environ = os.environ if environ is None else environ
    account_id = (environ.get("CLOUDFLARE_ACCOUNT_ID") or "").strip()
    api_token = (environ.get("CLOUDFLARE_API_TOKEN") or "").strip()
    model = (environ.get("CLOUDFLARE_MODEL") or "").strip() or DEFAULT_MODEL

    missing = [
        name
        for name, value in (
            ("CLOUDFLARE_ACCOUNT_ID", account_id),
            ("CLOUDFLARE_API_TOKEN", api_token),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Missing Cloudflare configuration: " + ", ".join(missing)
        )

    return {
        "provider": PROVIDER,
        "account_id": account_id,
        "api_token": api_token,
        "model": model,
    }


def get_openai_compatible_base_url(account_id):
    return (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{account_id}/ai/v1"
    )


class _ChatCompletions:
    def __init__(self, client):
        self._client = client

    def create(self, **kwargs):
        return self._client.create_completion(kwargs)


class _Chat:
    def __init__(self, completions):
        self.completions = completions


class CloudflareClient:
    def __init__(
        self,
        max_retries=2,
        environ=None,
        timeout=DEFAULT_TIMEOUT_SECONDS,
    ):
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer.")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive number of seconds.")
        self.config = get_model_config(environ=environ)
        self.max_retries = max_retries
        self.timeout = float(timeout)
        self.chat = _Chat(_ChatCompletions(self))

    def create_completion(self, payload):
        base_url = get_openai_compatible_base_url(self.config["account_id"])
        url = f"{base_url}/chat/completions"
        body = json.dumps(payload).encode("utf-8")

        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                url,
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {self.config['api_token']}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as error:
                response_body = error.read().decode("utf-8", errors="replace")
                retryable = error.code == 429 or 500 <= error.code <= 599
                if not retryable or attempt >= self.max_retries:
                    raise CloudflareAPIError(error.code, response_body) from error
                time.sleep(0.25 * (2 ** attempt))
            except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError):
                if attempt >= self.max_retries:
                    raise
                time.sleep(0.25 * (2 ** attempt))

        choices = data.get("choices", [])
        normalized = []
        for choice in choices:
            message = choice.get("message") or {}
            normalized.append(SimpleNamespace(
                finish_reason=choice.get("finish_reason"),
                message=SimpleNamespace(content=message.get("content")),
            ))
        return SimpleNamespace(choices=normalized)


def get_client(max_retries=2, environ=None, timeout=DEFAULT_TIMEOUT_SECONDS):
    return CloudflareClient(
        max_retries=max_retries,
        environ=environ,
        timeout=timeout,
    )
