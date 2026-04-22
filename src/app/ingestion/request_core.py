import requests as req
from requests.exceptions import ConnectionError, Timeout
from tenacity import (
    retry,
    retry_if_exception_type,
    retry_if_result,
    stop_after_attempt,
    wait_exponential,
)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def is_retryable(response: req.Response) -> bool:
    return response.status_code in RETRYABLE_STATUS_CODES


@retry(
    wait=wait_exponential(multiplier=1, min=2, max=10),
    stop=stop_after_attempt(5),
    retry=(
        retry_if_exception_type((ConnectionError, Timeout))
        | retry_if_result(is_retryable)
    ),
    reraise=True,
)
def fetch_dataset(url: str, params: dict | None = None) -> req.Response:
    if params is not None:
        resp = req.get(url, params=params, timeout=(3.05, 10))
    else:
        resp = req.get(url, timeout=(3.05, 10))

    if resp.status_code not in RETRYABLE_STATUS_CODES:
        resp.raise_for_status()

    return resp
