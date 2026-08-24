# API Client Usage & Assertion Helpers

## Using `APIClient`

The `APIClient` encapsulates HTTP verbs, headers, base URLs, and query parameters:

```python
from framework.clients.api.client import APIClient


def test_api_crud_operations(api_client: APIClient) -> None:
    # GET request with query params
    res = api_client.get("/api/v1/items", params={"category": "electronics", "limit": 10})
    assert res.status_code == 200

    # POST request with JSON body
    post_res = api_client.post("/api/v1/items", json={"name": "Laptop", "price": 999.99})
    assert post_res.status_code == 201
    item_id = post_res.json()["id"]

    # PUT request
    put_res = api_client.put(f"/api/v1/items/{item_id}", json={"price": 899.99})
    assert put_res.status_code == 200

    # DELETE request
    del_res = api_client.delete(f"/api/v1/items/{item_id}")
    assert del_res.status_code == 204
```

---

## Assertion Helpers

The framework provides assertion utilities in `framework.clients.api.assertions`:

```python
from framework.clients.api.assertions import (
    assert_header_value,
    assert_json_path,
    assert_response_time_under,
    assert_status_code,
)


def test_assertions(api_client: APIClient) -> None:
    response = api_client.get("/api/v1/health")

    # Assert exact status code with informative error message
    assert_status_code(response, 200)

    # Assert response time under 500ms
    assert_response_time_under(response, max_ms=500.0)

    # Assert response header
    assert_header_value(response, "content-type", "application/json")

    # Assert JSON property
    assert_json_path(response, "status", "healthy")
```
