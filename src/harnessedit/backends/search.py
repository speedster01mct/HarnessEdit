from __future__ import annotations

import hashlib
import io
import ipaddress
import os
import re
import time
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from PIL import Image, UnidentifiedImageError

from harnessedit.backends.http_client import exponential_retry_delay, request_with_retry


DEFAULT_IMAGE_DIR = str(Path(tempfile.gettempdir()) / "harnessedit_images")
DEFAULT_MAX_IMAGE_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_PAGE_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_TEXT_CHARS = 4000
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome Safari EditRouter-Search"
)
BLOCKED_HOST_TOKENS = ("youtube.com", "youtu.be")
BLOCKED_SUFFIXES = (".pdf",)
LOW_QUALITY_HOST_TOKENS = (
    "medium.com",
    "substack.com",
    "blog.",
    "news.",
    "linkedin.com",
    "instagram.com",
    "tiktok.com",
    "facebook.com",
    "x.com",
    "twitter.com",
    "reddit.com",
    "zhihu.com",
    "bilibili.com",
    "weibo.com",
)
PREFERRED_HOST_TOKENS = (
    "wikipedia.org",
    "wikimedia.org",
    ".gov",
    ".edu",
    ".org",
)


class SearchRequestError(RuntimeError):
    """Raised when a configured search backend request fails."""


@dataclass(frozen=True)
class SearchBackendSpec:
    name: str
    base_url: str
    api_key_env: str
    api_key: str = field(default="", repr=False)
    default_params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, data: dict[str, Any]) -> "SearchBackendSpec":
        default_params = dict(data.get("default_params", {}) or {})
        return cls(
            name=str(data["default"]),
            base_url=str(data["base_url"]),
            api_key_env=str(data.get("api_key_env") or ""),
            api_key=str(data.get("api_key") or "").strip(),
            default_params=default_params,
        )


@dataclass
class SerperSearchBackend:
    """Serper-compatible text and image search backend."""

    spec: SearchBackendSpec
    timeout: float = 30.0
    max_retries: int = 3
    last_tool_calls: int = 0
    _query_results: dict[tuple[str, str], tuple[int, dict[str, Any]]] = field(default_factory=dict, repr=False)

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def base_url(self) -> str:
        return self.spec.base_url.rstrip("/")

    @property
    def download_images(self) -> bool:
        return bool(self.spec.default_params.get("download_images", False))

    @property
    def download_dir(self) -> Path:
        raw = str(self.spec.default_params.get("download_dir", DEFAULT_IMAGE_DIR))
        path = Path(raw)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def max_image_bytes(self) -> int:
        return int(self.spec.default_params.get("max_image_bytes", DEFAULT_MAX_IMAGE_BYTES))

    @property
    def max_image_pixels(self) -> int:
        return int(self.spec.default_params.get("max_image_pixels", 40_000_000))

    @property
    def fetch_pages(self) -> bool:
        return self.spec.default_params.get("fetch_pages", False) is True

    def _results(self, path: str, query: str, limit: int) -> dict[str, Any]:
        key = path, query.casefold()
        cached = self._query_results.pop(key, None)
        self._query_results.clear()
        self.last_tool_calls = 0
        if cached is not None and limit > cached[0]:
            payload = cached[1]
        else:
            self.last_tool_calls = 1
            payload = self._post(path, {"q": query, "num": max(6, limit * 2)})
        self._query_results[key] = limit, payload
        return payload

    @property
    def max_page_bytes(self) -> int:
        return int(self.spec.default_params.get("max_page_bytes", DEFAULT_MAX_PAGE_BYTES))

    @property
    def max_text_chars(self) -> int:
        return int(self.spec.default_params.get("max_text_chars", DEFAULT_MAX_TEXT_CHARS))

    @property
    def content_timeout(self) -> float:
        return max(
            1.0,
            float(self.spec.default_params.get("content_timeout", min(self.timeout, 12.0))),
        )

    @property
    def connect_timeout(self) -> float:
        return max(
            1.0,
            float(self.spec.default_params.get("connect_timeout", 5.0)),
        )

    @property
    def content_max_retries(self) -> int:
        return max(1, int(self.spec.default_params.get("content_max_retries", 1)))

    @property
    def content_deadline_seconds(self) -> float:
        return max(
            self.content_timeout,
            float(self.spec.default_params.get("content_deadline_seconds", 20.0)),
        )

    @property
    def max_download_requests(self) -> int:
        return max(1, int(self.spec.default_params.get("max_download_requests", 6)))

    @property
    def user_agent(self) -> str:
        return str(self.spec.default_params.get("user_agent") or DEFAULT_USER_AGENT)

    def text(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        query = (query or "").strip()
        limit = max(0, int(top_k))
        if not query or limit == 0:
            return []
        payload = self._results("/search", query, limit)
        organic = _result_list(payload, "organic", "/search")

        candidates: list[dict[str, Any]] = []
        for result_rank, item in enumerate(organic):
            url = str(item.get("link") or "").strip()
            if not url or _should_skip_url(url):
                continue
            candidate = {
                "kind": "text",
                "query": query,
                "title": str(item.get("title") or "").strip() or url,
                "snippet": str(item.get("snippet") or "").strip(),
                "source_url": url,
                "source": _source(url),
                "result_rank": result_rank,
            }
            candidate["quality_score"] = _score_evidence(candidate, query)
            candidates.append(candidate)
        candidates.sort(key=lambda item: _score_evidence(item, query), reverse=True)
        selected = candidates[:limit]
        for index, item in enumerate(selected):
            precision = bool(re.search(r"date|deadline|time|where|city|rule|日期|时间|地点|主办|规则|截止", query, re.I))
            on_demand = self.spec.default_params.get("fetch_pages") == "auto" and index == 0 and (
                precision or len(item.get("snippet", "")) < 160)
            pages = payload.setdefault("_retrieved_pages", {})
            source_url = str(item["source_url"])
            if (self.fetch_pages or on_demand) and source_url not in pages:
                pages[source_url] = self._fetch_text(source_url, query)
            page = pages.get(source_url)
            if page:
                item.update(page)
                item["retrieved_text"] = _collapse_space(
                    f"{item.get('snippet', '')} {item.get('retrieved_text', '')}"
                )[: self.max_text_chars]
                item["retrieval_status"] = "page_fetched"
            else:
                snippet = str(item.get("snippet") or item.get("title") or "").strip()
                item["retrieved_text"] = snippet[: self.max_text_chars]
                item["retrieved_url"] = str(item["source_url"])
                item["content_sha256"] = hashlib.sha256(
                    item["retrieved_text"].encode("utf-8")
                ).hexdigest()
                item["retrieval_status"] = "search_snippet"
            item["retrieved_at"] = datetime.now(timezone.utc).isoformat()
            item["quality_score"] = _score_evidence(item, query)
        return selected

    def image(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        query = (query or "").strip()
        limit = max(0, int(top_k))
        if not query or limit == 0:
            return []
        payload = self._results("/images", query, limit)
        raw_results = _result_list(payload, "images", "/images")

        candidates: list[dict[str, Any]] = []
        for result_rank, raw in enumerate(raw_results):
            image_url = str(raw.get("imageUrl") or "").strip()
            if not image_url:
                continue
            thumbnail_url = str(raw.get("thumbnailUrl") or "").strip()
            page_url = str(raw.get("link") or "").strip()
            item = {
                "kind": "image",
                "query": query,
                "title": str(raw.get("title") or "").strip() or image_url,
                "snippet": str(raw.get("source") or "").strip(),
                "source": _source(page_url),
                "source_url": page_url,
                "image_url": image_url,
                "result_rank": result_rank,
                "_thumbnail_url": thumbnail_url,
            }
            item["quality_score"] = _score_evidence(item, query)
            candidates.append(item)
        candidates.sort(
            key=lambda item: (
                float(item.get("quality_score") or 0.0),
                -int(item.get("result_rank") or 0),
            ),
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        download_requests = 0
        for item in candidates:
            if len(results) >= limit:
                break
            image_url = str(item["image_url"])
            thumbnail_url = str(item.pop("_thumbnail_url", ""))
            local_path = ""
            downloaded_image_url = ""
            if self.download_images:
                for candidate_url in _unique_urls([image_url, thumbnail_url]):
                    if download_requests >= self.max_download_requests:
                        break
                    download_requests += 1
                    local_path = self._download(candidate_url)
                    if local_path:
                        downloaded_image_url = candidate_url
                        break
            if self.download_images and not local_path:
                if download_requests >= self.max_download_requests:
                    break
                continue
            item["local_path"] = local_path
            if downloaded_image_url:
                item["downloaded_image_url"] = downloaded_image_url
            if local_path:
                content = Path(local_path).read_bytes()
                width, height = _image_dimensions(content)
                item["content_sha256"] = hashlib.sha256(content).hexdigest()
                item["bytes"] = len(content)
                item["width"] = width
                item["height"] = height
                item["retrieved_at"] = datetime.now(timezone.utc).isoformat()
                item["quality_score"] = float(item["quality_score"]) + _image_quality_bonus(
                    width,
                    height,
                )
            results.append(item)
        results.sort(
            key=lambda item: (
                float(item.get("quality_score") or 0.0),
                -int(item.get("result_rank") or 0),
            ),
            reverse=True,
        )
        return results

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = self._url(path)
        headers = {
            "Content-Type": "application/json",
            "X-API-KEY": self._api_key(),
        }

        def request() -> dict[str, Any]:
            response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()
            parsed = response.json()
            if not isinstance(parsed, dict):
                raise SearchRequestError(f"Search {path} response must be a JSON object")
            return parsed

        return request_with_retry(
            request,
            max_retries=self.max_retries,
            label=f"search {path}",
            error_cls=SearchRequestError,
            retry_delay=exponential_retry_delay,
            sleep=time.sleep,
        )

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def _api_key(self) -> str:
        env_name = self.spec.api_key_env.strip()
        api_key = (os.environ.get(env_name) or "").strip() if env_name else ""
        if not api_key:
            api_key = self.spec.api_key.strip()
        if not api_key:
            env_hint = f"set {env_name} or " if env_name else ""
            raise SearchRequestError(
                f"{env_hint}configure search.api_key before using "
                f"search backend '{self.name}' in real mode"
            )
        return api_key

    def _download(self, image_url: str) -> str:
        if not _is_public_http_url(image_url):
            return ""
        cached = self._cached_path(image_url)
        if cached is not None and _is_valid_image(
            cached.read_bytes(),
            self.max_image_pixels,
        ):
            return str(cached)
        target = self._local_path_for(image_url)
        self.last_tool_calls += 1
        started = time.perf_counter()

        def request():
            response = requests.get(
                image_url,
                timeout=(self.connect_timeout, self.content_timeout),
                stream=True,
                allow_redirects=True,
                headers={
                    "User-Agent": self.user_agent,
                    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                },
            )
            response.raise_for_status()
            if not _is_public_http_url(str(response.url)):
                response.close()
                raise SearchRequestError("image download redirected to a non-public URL")
            return response

        try:
            response = request_with_retry(
                request,
                max_retries=self.content_max_retries,
                label="image download",
                error_cls=SearchRequestError,
                retry_delay=exponential_retry_delay,
                sleep=time.sleep,
            )
        except SearchRequestError:
            return ""

        try:
            remaining = self.content_deadline_seconds - (time.perf_counter() - started)
            if remaining <= 0:
                return ""
            content = _read_image_content(
                response,
                self.max_image_bytes,
                max_seconds=remaining,
            )
            content_type = (
                str(response.headers.get("Content-Type", ""))
                .split(";", 1)[0]
                .strip()
                .lower()
            )
        except requests.RequestException:
            return ""
        finally:
            response.close()
        if not _is_valid_image(content, self.max_image_pixels):
            return ""
        suffix = _extension_from_content_type(content_type) or target.suffix
        target = target.with_suffix(suffix)
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=".search-", delete=False
        ) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(content)
                handle.flush()
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        return str(target)

    def _cached_path(self, image_url: str) -> Path | None:
        stem = self._local_path_for(image_url).stem
        for suffix in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
            path = self.download_dir / f"{stem}{suffix}"
            if path.is_file() and path.stat().st_size > 0:
                return path
        return None

    def _local_path_for(self, image_url: str) -> Path:
        digest = hashlib.sha1(image_url.encode("utf-8")).hexdigest()[:24]
        suffix = ".jpg"
        parsed = urlparse(image_url)
        ext = Path(parsed.path).suffix.lower()
        if ext in {".jpg", ".jpeg", ".png", ".webp", ".gif"}:
            suffix = ext
        return self.download_dir / f"{digest}{suffix}"

    def _fetch_text(self, source_url: str, query: str) -> dict[str, Any] | None:
        if not _is_public_http_url(source_url):
            return None
        self.last_tool_calls += 1
        started = time.perf_counter()

        def request():
            response = requests.get(
                source_url,
                timeout=(self.connect_timeout, self.content_timeout),
                stream=True,
                allow_redirects=True,
                headers={
                    "User-Agent": self.user_agent,
                    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
                },
            )
            response.raise_for_status()
            if not _is_public_http_url(str(response.url)):
                response.close()
                raise SearchRequestError("page fetch redirected to a non-public URL")
            return response

        try:
            response = request_with_retry(
                request,
                max_retries=self.content_max_retries,
                label="page fetch",
                error_cls=SearchRequestError,
                retry_delay=exponential_retry_delay,
                sleep=time.sleep,
            )
        except SearchRequestError:
            return None
        try:
            content_type = str(response.headers.get("Content-Type", "")).casefold()
            if content_type and not any(
                token in content_type
                for token in ("text/html", "application/xhtml+xml", "text/plain")
            ):
                return None
            remaining = self.content_deadline_seconds - (time.perf_counter() - started)
            if remaining <= 0:
                return None
            raw = _read_limited_content(
                response,
                self.max_page_bytes,
                max_seconds=remaining,
            )
            if not raw:
                return None
            encoding = response.encoding or "utf-8"
            decoded = raw.decode(encoding, errors="replace")
            text = _html_text(decoded) if "html" in content_type or "<html" in decoded[:500].casefold() else decoded
            text = _relevant_excerpt(text, query, self.max_text_chars)
            if len(text) < 40:
                return None
            return {
                "retrieved_text": text,
                "retrieved_url": str(response.url),
                "content_sha256": hashlib.sha256(raw).hexdigest(),
                "content_type": content_type.split(";", 1)[0],
                "bytes": len(raw),
            }
        except requests.RequestException:
            return None
        finally:
            response.close()


def build_search_backend(config: dict[str, Any]):
    spec = SearchBackendSpec.from_config(dict(config))
    timeout = float(spec.default_params.get("timeout", 30.0))
    max_retries = int(spec.default_params.get("max_retries", 3))
    return SerperSearchBackend(spec=spec, timeout=timeout, max_retries=max_retries)


def _result_list(payload: dict[str, Any], field: str, path: str) -> list[dict[str, Any]]:
    if field not in payload:
        # Serper may omit the result family entirely for a valid zero-hit query.
        # HTTP/API failures are handled in _post; an absent organic/images array is
        # therefore an empty result set that the Primitive may retry with a broader query.
        return []
    value = payload[field]
    if not isinstance(value, list):
        raise SearchRequestError(f"Search {path} {field} must be a list")
    if any(not isinstance(item, dict) for item in value):
        raise SearchRequestError(f"Search {path} {field} items must be objects")
    return value


def _unique_urls(urls: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for url in urls:
        url = (url or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        unique.append(url)
    return unique


def _read_image_content(
    response: Any,
    max_bytes: int,
    *,
    max_seconds: float | None = None,
) -> bytes:
    return _read_limited_content(response, max_bytes, max_seconds=max_seconds)


def _read_limited_content(
    response: Any,
    max_bytes: int,
    *,
    max_seconds: float | None = None,
) -> bytes:
    content_length = response.headers.get("Content-Length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                return b""
        except (TypeError, ValueError):
            pass
    chunks: list[bytes] = []
    size = 0
    started = time.perf_counter()
    for chunk in response.iter_content(chunk_size=64 * 1024):
        if max_seconds is not None and time.perf_counter() - started > max_seconds:
            return b""
        if not chunk:
            continue
        size += len(chunk)
        if size > max_bytes:
            return b""
        chunks.append(chunk)
    return b"".join(chunks)


class _VisibleTextParser(HTMLParser):
    _SKIPPED = {"script", "style", "noscript", "svg", "canvas", "template"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag.casefold() in self._SKIPPED:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in self._SKIPPED and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data.strip():
            self.parts.append(data)


def _html_text(value: str) -> str:
    parser = _VisibleTextParser()
    try:
        parser.feed(value)
        parser.close()
    except Exception:
        return ""
    return " ".join(parser.parts)


def _collapse_space(value: str) -> str:
    return " ".join(value.split())


def _relevant_excerpt(value: str, query: str, max_chars: int) -> str:
    text = _collapse_space(value)
    limit = max(1, int(max_chars))
    if len(text) <= limit:
        return text
    lowered = text.casefold()
    positions: list[int] = []
    for token in _query_tokens(query):
        position = lowered.find(token)
        if position >= 0 and all(abs(position - seen) > 240 for seen in positions):
            positions.append(position)
        if len(positions) >= 4:
            break
    if not positions:
        return text[:limit]
    window = max(300, limit // len(positions))
    excerpts: list[str] = []
    for position in positions:
        start = max(0, position - window // 3)
        excerpts.append(text[start : start + window])
    return " ... ".join(excerpts)[:limit]


def _is_public_http_url(value: str) -> bool:
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    hostname = parsed.hostname.casefold().rstrip(".")
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        return False
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return True
    return not (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    )


def _source(url: str) -> str:
    if not url:
        return ""
    return urlparse(url).netloc.removeprefix("www.")


def _extension_from_content_type(content_type: str) -> str:
    if content_type in {"image/jpeg", "image/jpg"}:
        return ".jpg"
    if content_type == "image/png":
        return ".png"
    if content_type == "image/webp":
        return ".webp"
    if content_type == "image/gif":
        return ".gif"
    return ""


def _looks_like_image(content: bytes) -> bool:
    if content.startswith(b"\xff\xd8\xff"):
        return True
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return True
    if content.startswith((b"GIF87a", b"GIF89a")):
        return True
    return False


def _image_dimensions(content: bytes) -> tuple[int, int]:
    try:
        with Image.open(io.BytesIO(content)) as image:
            return int(image.width), int(image.height)
    except (OSError, UnidentifiedImageError):
        return 0, 0


def _is_valid_image(content: bytes, max_pixels: int) -> bool:
    if not _looks_like_image(content):
        return False
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.width <= 0 or image.height <= 0:
                return False
            if image.width * image.height > max(1, int(max_pixels)):
                return False
            image.verify()
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
        return False
    return True


def _should_skip_url(url: str) -> bool:
    lowered = url.casefold()
    if any(token in lowered for token in BLOCKED_HOST_TOKENS):
        return True
    path = urlparse(lowered).path
    if any(path.endswith(suffix) for suffix in BLOCKED_SUFFIXES):
        return True
    return False


def _score_evidence(item: dict[str, Any], query: str) -> int:
    score = 0
    domain = urlparse(str(item.get("source_url", ""))).netloc.casefold()
    title = str(item.get("title", "")).casefold()
    snippet = str(item.get("snippet", "")).casefold()
    if any(token in domain for token in PREFERRED_HOST_TOKENS):
        score += 4
    if any(token in domain for token in LOW_QUALITY_HOST_TOKENS):
        score -= 4
    if "official" in title or "official" in snippet:
        score += 2
    for token in _query_tokens(query):
        if token in domain:
            score += 2
        if token in title:
            score += 1
        if token in snippet:
            score += 1
    return score


def _image_quality_bonus(width: int, height: int) -> float:
    pixels = max(0, int(width)) * max(0, int(height))
    if pixels >= 1_000_000:
        return 3.0
    if pixels >= 500_000:
        return 2.0
    if pixels >= 200_000:
        return 1.0
    if pixels and pixels < 65_536:
        return -2.0
    return 0.0


def _query_tokens(query: str) -> list[str]:
    stopwords = {
        "what", "does", "look", "like", "the", "and", "from", "with", "official",
        "source", "image", "visual", "reference",
    }
    parts = re.findall(r"[a-z]+|\d+|[\u4e00-\u9fff]{2,}", query.casefold())
    tokens: list[str] = []
    for token in parts:
        if len(token) >= 3 and token not in stopwords and token not in tokens:
            tokens.append(token)
    return tokens
