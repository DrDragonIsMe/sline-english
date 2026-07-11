import requests
import trafilatura


def fetch_text(url: str, timeout: int = 15) -> str:
    """Fetch the main text content from a URL."""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"无法抓取 URL：{exc}") from exc

    downloaded = trafilatura.extract(
        response.text,
        include_comments=False,
        include_tables=False,
        deduplicate=True,
        target_language=None,
    )

    if not downloaded or not downloaded.strip():
        raise RuntimeError("未能从该 URL 提取到正文内容")

    return downloaded.strip()
