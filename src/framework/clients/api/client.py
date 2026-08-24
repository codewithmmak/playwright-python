import time
from typing import Any

import httpx
from pydantic import BaseModel
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from framework.clients.api.auth import AuthStrategy
from framework.clients.api.response import APIResponse
from framework.core.exceptions import APIClientError
from framework.core.logging import get_logger

logger = get_logger("framework.api.client")


class APIClient:
    """HTTP API client with automated logging, auth injection, and error handling."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        auth: AuthStrategy | None = None,
        default_headers: dict[str, str] | None = None,
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.auth = auth
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if default_headers:
            headers.update(default_headers)

        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout_seconds,
            follow_redirects=True,
            transport=transport,
        )

    def close(self) -> None:
        """Close the underlying HTTPX connection pool."""
        self._client.close()

    def __enter__(self) -> "APIClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def request(
        self,
        method: str,
        endpoint: str,
        params: dict[str, Any] | None = None,
        json_data: dict[str, Any] | list[Any] | BaseModel | None = None,
        headers: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
    ) -> APIResponse:
        """Execute an HTTP request with logging and structured response wrapping."""
        target_endpoint = endpoint if endpoint.startswith("/") else f"/{endpoint}"
        req_headers = dict(self._client.headers)
        if headers:
            req_headers.update(headers)

        if self.auth:
            self.auth.apply(req_headers)

        payload: Any = None
        if isinstance(json_data, BaseModel):
            payload = json_data.model_dump(mode="json", by_alias=True)
        elif json_data is not None:
            payload = json_data

        timeout = timeout_seconds or self.timeout_seconds

        logger.info("API Request: %s %s%s", method.upper(), self.base_url, target_endpoint)
        if params:
            logger.debug("Query params: %s", params)

        def _execute() -> httpx.Response:
            return self._client.request(
                method=method.upper(),
                url=target_endpoint,
                params=params,
                json=payload,
                headers=req_headers,
                timeout=timeout,
            )

        start_time = time.perf_counter()
        try:
            if self.max_retries > 0:
                retryer = Retrying(
                    stop=stop_after_attempt(self.max_retries + 1),
                    wait=wait_exponential(multiplier=0.5, min=0.5, max=5.0),
                    retry=retry_if_exception_type((httpx.TransportError, httpx.TimeoutException)),
                    reraise=True,
                )
                raw_response = retryer(_execute)
            else:
                raw_response = _execute()

            elapsed_seconds = time.perf_counter() - start_time
            logger.info(
                "API Response: %s %s -> Status %d (%.3fs)",
                method.upper(),
                target_endpoint,
                raw_response.status_code,
                elapsed_seconds,
            )
            return APIResponse(raw_response=raw_response, elapsed_seconds=elapsed_seconds)
        except httpx.TimeoutException as exc:
            elapsed_seconds = time.perf_counter() - start_time
            logger.error("API Timeout: %s %s after %.3fs", method, target_endpoint, elapsed_seconds)
            raise APIClientError(
                f"Request to {method} {self.base_url}{target_endpoint} timed out after {timeout}s",
                details={"method": method, "endpoint": target_endpoint, "timeout": timeout},
            ) from exc
        except httpx.RequestError as exc:
            elapsed_seconds = time.perf_counter() - start_time
            logger.error("API Connection Error: %s %s: %s", method, target_endpoint, exc)
            raise APIClientError(
                f"Network/Connection error for {method} {self.base_url}{target_endpoint}: {exc}",
                details={"method": method, "endpoint": target_endpoint, "error": str(exc)},
            ) from exc

    def get(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
    ) -> APIResponse:
        """Send a GET request."""
        return self.request(
            "GET", endpoint, params=params, headers=headers, timeout_seconds=timeout_seconds
        )

    def post(
        self,
        endpoint: str,
        json: dict[str, Any] | list[Any] | BaseModel | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
    ) -> APIResponse:
        """Send a POST request."""
        return self.request(
            "POST",
            endpoint,
            params=params,
            json_data=json,
            headers=headers,
            timeout_seconds=timeout_seconds,
        )

    def put(
        self,
        endpoint: str,
        json: dict[str, Any] | list[Any] | BaseModel | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
    ) -> APIResponse:
        """Send a PUT request."""
        return self.request(
            "PUT",
            endpoint,
            params=params,
            json_data=json,
            headers=headers,
            timeout_seconds=timeout_seconds,
        )

    def patch(
        self,
        endpoint: str,
        json: dict[str, Any] | list[Any] | BaseModel | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
    ) -> APIResponse:
        """Send a PATCH request."""
        return self.request(
            "PATCH",
            endpoint,
            params=params,
            json_data=json,
            headers=headers,
            timeout_seconds=timeout_seconds,
        )

    def delete(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
    ) -> APIResponse:
        """Send a DELETE request."""
        return self.request(
            "DELETE",
            endpoint,
            params=params,
            headers=headers,
            timeout_seconds=timeout_seconds,
        )
