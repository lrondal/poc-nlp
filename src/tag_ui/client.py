"""HTTP client of the prediction API: the only place that knows the API's address and routes."""

import os

import httpx

DEFAULT_API_URL = "http://localhost:8000"
TIMEOUT_SECONDS = 60.0  # the DL model on CPU can take a while on a full batch


def api_url() -> str:
    """The API's base address, from the `API_URL` environment variable."""
    return os.environ.get("API_URL", DEFAULT_API_URL).rstrip("/")


class ApiUnreachableError(Exception):
    def __init__(self, url: str, reason: str):
        super().__init__(f"The API at {url} cannot be reached: {reason}")
        self.url = url


class ApiRejectedError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(f"The API rejected the request ({status_code}): {detail}")
        self.status_code = status_code
        self.detail = detail


def _detail(response: httpx.Response) -> str:
    """The API's explanation: FastAPI's `detail`, flattened when it is a list of validation errors."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        return response.text or response.reason_phrase
    if isinstance(detail, list):  # pydantic validation errors
        return "; ".join(f"{'.'.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg')}" for e in detail)
    return str(detail)


class ApiClient:
    def __init__(self, base_url: str, http: httpx.Client | None = None):
        self.base_url = base_url
        self._http = http or httpx.Client(base_url=base_url, timeout=TIMEOUT_SECONDS)

    def _call(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.TransportError as e:
            raise ApiUnreachableError(self.base_url, str(e)) from e
        if response.is_error:
            raise ApiRejectedError(response.status_code, _detail(response))
        return response.json()

    def list_models(self) -> dict:
        """The `GET /models` payload: the default model's name and every model with its test metrics, best first."""
        return self._call("GET", "/models")

    def predict(self, title: str, model: str, threshold: float | None = None) -> dict:
        """Without a threshold, the model's own decision threshold applies."""
        params = {"model": model} if threshold is None else {"model": model, "threshold": threshold}
        return self._call("POST", "/predict", params=params, json={"title": title})

    def predict_batch(self, titles: list[str], model: str, thresholds: list[float | None] | None = None) -> dict:
        """Each title can have its own threshold; None means the model's own."""
        thresholds = thresholds or [None] * len(titles)
        items = [t if th is None else {"title": t, "threshold": th} for t, th in zip(titles, thresholds, strict=True)]
        return self._call("POST", "/predict/batch", params={"model": model}, json={"titles": items})

    def predict_file(self, content: bytes, filename: str, model: str) -> dict:
        files = {"file": (filename, content, "text/csv")}
        return self._call("POST", "/predict/batch/file", params={"model": model}, files=files)
