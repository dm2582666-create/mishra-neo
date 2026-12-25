#!/usr/bin/env python3
"""
Mishra Neo - Multi-Source Data Collector (`data_collector.py`)

Fetches clean multilingual text data (English, Coding, Science, General Knowledge,
and Hindi/Hinglish conversational data) into `corpus.txt` using a strict 3-tier
priority fallback system:

    Priority 1 (Primary):           SearXNG JSON API (local or public instances)
    Priority 2 (Secondary Fallback): DuckDuckGo Search (`duckduckgo-search` / `DDGS`)
    Priority 3 (Tertiary Fallback):  Wikipedia (`wikipedia-api` + Search REST API)

Every query logs which source was used, any fallback reason, and final statistics.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

import requests
from tqdm import tqdm

# Optional graceful imports so syntax checks and partial environments stay safe
try:
    from duckduckgo_search import DDGS
except ImportError:
    try:
        from ddgs import DDGS  # Support renamed package if installed
    except ImportError:
        DDGS = None  # type: ignore[assignment]

try:
    import wikipediaapi
except ImportError:
    wikipediaapi = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Default Topic Queries (General Knowledge, Coding, Science, Hindi/Hinglish)
# ---------------------------------------------------------------------------

DEFAULT_QUERIES: List[Tuple[str, str, str]] = [
    # (category, language, query)
    # --- General Knowledge ---
    ("general_knowledge", "en", "Artificial intelligence overview and history"),
    ("general_knowledge", "en", "History of India ancient to modern era"),
    ("general_knowledge", "en", "World geography continents oceans major rivers"),
    ("general_knowledge", "en", "Indian space research organisation ISRO missions"),
    ("general_knowledge", "en", "Renewable energy solar wind hydroelectric power"),
    ("general_knowledge", "en", "Economics inflation GDP supply and demand explained"),
    ("general_knowledge", "en", "World literature classic authors and novels"),
    ("general_knowledge", "en", "Human nutrition balanced diet vitamins and minerals"),
    ("general_knowledge", "en", "Cybersecurity basics encryption phishing firewalls"),
    ("general_knowledge", "en", "Climate change causes effects and solutions"),
    # --- Coding & Software Engineering ---
    ("coding", "en", "Python programming tutorial functions loops dictionaries"),
    ("coding", "en", "Data structures and algorithms arrays trees graphs sorting"),
    ("coding", "en", "PyTorch neural networks tensors autograd training loop"),
    ("coding", "en", "Transformer architecture attention mechanism deep learning"),
    ("coding", "en", "Git version control branching merging pull requests"),
    ("coding", "en", "REST API design HTTP methods status codes JSON"),
    ("coding", "en", "SQL databases indexing joins normalization tutorial"),
    ("coding", "en", "JavaScript async await promises event loop explained"),
    ("coding", "en", "Docker containers images Dockerfile deployment basics"),
    ("coding", "en", "Object oriented programming encapsulation inheritance polymorphism"),
    # --- Science & Mathematics ---
    ("science", "en", "Quantum mechanics wave particle duality superposition"),
    ("science", "en", "Photosynthesis cellular respiration biology explained"),
    ("science", "en", "Linear algebra vectors matrices eigenvalues machine learning"),
    ("science", "en", "Probability statistics Bayes theorem distributions"),
    ("science", "en", "Solar system planets black holes galaxies astrophysics"),
    ("science", "en", "Thermodynamics laws entropy heat transfer physics"),
    ("science", "en", "Organic chemistry carbon bonds functional groups"),
    ("science", "en", "DNA genetics CRISPR gene editing biotechnology"),
    ("science", "en", "Calculus derivatives integrals chain rule gradient descent"),
    ("science", "en", "Neuroscience human brain neurons synapses memory"),
    # --- Hinglish & Hindi-English Conversational Data ---
    ("hinglish", "en", "Hinglish daily conversation sentences with English meaning"),
    ("hinglish", "en", "How to learn Python programming in Hinglish beginners guide"),
    ("hinglish", "en", "Machine learning kya hota hai Hinglish explanation"),
    ("hinglish", "en", "Artificial intelligence benefits and future in Hinglish"),
    ("hinglish", "en", "Common Hindi English chat phrases everyday conversation"),
    ("hinglish", "en", "Study tips focus productivity advice in Hinglish"),
    ("hinglish", "en", "Interview questions and answers in Hindi and English"),
    ("hinglish", "en", "Coding career roadmap India tips Hinglish blog"),
    # --- Devanagari Hindi Knowledge ---
    ("hindi", "hi", "कृत्रिम बुद्धिमत्ता Artificial Intelligence क्या है"),
    ("hindi", "hi", "भारत का इतिहास और संस्कृति"),
    ("hindi", "hi", "विज्ञान और प्रौद्योगिकी का महत्व"),
    ("hindi", "hi", "पायथन प्रोग्रामिंग भाषा परिचय"),
    ("hindi", "hi", "सौरमंडल और अंतरिक्ष विज्ञान"),
    ("hindi", "hi", "पर्यावरण संरक्षण और जलवायु परिवर्तन"),
]

# Optional lightweight conversational seed (only appended when --include-seed is passed)
HINGLISH_CONVERSATION_SEED: List[str] = [
    "<|user|>\nNamaste Mishra Neo! Kaise ho?\n<|assistant|>\nNamaste! Main bilkul theek hoon. Bataiye aaj main aapki kya madad kar sakta hoon?\n<|end|>",
    "<|user|>\nWhat is Python used for?\n<|assistant|>\nPython is a versatile, high-level programming language used for AI/ML, web development, automation, data analysis, and scientific computing.\n<|end|>",
    "<|user|>\nMachine learning aur deep learning mein kya farq hai?\n<|assistant|>\nMachine learning mein algorithms data se patterns seekhte hain (jaise decision trees ya linear regression). Deep learning usi ka ek subset hai jo multi-layer neural networks use karta hai, jo images, text aur audio ke liye bahut powerful hota hai.\n<|end|>",
    "<|user|>\nExplain Transformer attention in simple words.\n<|assistant|>\nAttention lets a model weigh which words in a sentence matter most when understanding or predicting the next word. For example, in 'The cat sat on its mat', attention links 'its' strongly to 'cat'.\n<|end|>",
    "<|user|>\nCoding seekhne ka best tarika kya hai?\n<|assistant|>\nRoz thoda practice karo, chhote projects banao, errors ko dhyan se padho, aur ek language jaise Python se strong foundation banao. Consistency sabse zyada zaroori hai.\n<|end|>",
    "<|user|>\nकृत्रिम बुद्धिमत्ता (AI) क्या होती है?\n<|assistant|>\nकृत्रिम बुद्धिमत्ता कंप्यूटर विज्ञान की वह शाखा है जो मशीनों को इंसान जैसी सोचने, सीखने, समस्या सुलझाने और निर्णय लेने की क्षमता देती है।\n<|end|>",
]


# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

def setup_logging(log_path: str) -> logging.Logger:
    """Configure dual logging to console and file."""
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("MishraNeo.DataCollector")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


# ---------------------------------------------------------------------------
# Text Cleaning & Preprocessing
# ---------------------------------------------------------------------------

RE_SCRIPT_STYLE = re.compile(r"<(script|style)[^>]*>.*?</\1>", flags=re.IGNORECASE | re.DOTALL)
RE_HTML_TAGS = re.compile(r"<[^>]+>")
RE_URLS = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
RE_MARKDOWN_LINKS = re.compile(r"\[([^\]]+)\]\([^)]*\)")
RE_BROKEN_BRACKETS = re.compile(r"\[\s*\d+\s*\]|\[\s*edit\s*\]|\[\s*citation needed\s*\]", flags=re.IGNORECASE)
RE_MULTI_SPACE = re.compile(r"[ \t\r\f\v]+")
RE_MULTI_NEWLINE = re.compile(r"\n{3,}")
# Keep ASCII, common punctuation/math symbols, Latin-1/extended, and Devanagari (\u0900-\u097F)
RE_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

BOILERPLATE_PATTERNS = (
    "accept all cookies",
    "we use cookies",
    "privacy policy",
    "terms of service",
    "subscribe to our newsletter",
    "javascript is disabled",
    "enable javascript",
)


def clean_text(raw_text: str) -> str:
    """Clean raw scraped text while preserving English, code punctuation, and Devanagari."""
    if not raw_text:
        return ""

    text = html.unescape(raw_text)
    text = RE_SCRIPT_STYLE.sub(" ", text)
    text = RE_HTML_TAGS.sub(" ", text)
    text = RE_MARKDOWN_LINKS.sub(r"\1", text)
    text = RE_URLS.sub(" ", text)
    text = RE_BROKEN_BRACKETS.sub(" ", text)
    text = RE_CONTROL_CHARS.sub("", text)
    text = unicodedata.normalize("NFC", text)

    cleaned_lines: List[str] = []
    for line in text.splitlines():
        line = RE_MULTI_SPACE.sub(" ", line).strip()
        if not line:
            continue
        if len(line) < 20:
            continue
        lower_line = line.lower()
        if any(bp in lower_line for bp in BOILERPLATE_PATTERNS):
            continue
        # Remove lines that are mostly stray punctuation/symbols
        alnum_or_dev = sum(
            1 for ch in line if ch.isalnum() or ("\u0900" <= ch <= "\u097F")
        )
        if alnum_or_dev / max(len(line), 1) < 0.45:
            continue
        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)
    result = RE_MULTI_NEWLINE.sub("\n\n", result).strip()
    return result


def text_fingerprint(text: str) -> str:
    """Create a normalized hash for deduplication."""
    normalized = RE_MULTI_SPACE.sub(" ", text.lower()).strip()
    return hashlib.sha1(normalized.encode("utf-8", errors="ignore")).hexdigest()


# ---------------------------------------------------------------------------
# 3-Tier Priority Scraper
# ---------------------------------------------------------------------------

class MultiSourceCollector:
    """Collects text snippets with automatic fallback: SearXNG -> DuckDuckGo -> Wikipedia."""

    def __init__(
        self,
        searxng_urls: List[str],
        timeout: int = 8,
        min_chars: int = 200,
        max_results: int = 8,
        max_retries: int = 2,
        wiki_languages: Optional[List[str]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.searxng_urls = [u.rstrip("/") for u in searxng_urls if u.strip()]
        self.timeout = timeout
        self.min_chars = min_chars
        self.max_results = max_results
        self.max_retries = max_retries
        self.wiki_languages = wiki_languages or ["en", "hi"]
        self.logger = logger or logging.getLogger("MishraNeo.DataCollector")

        self.headers = {
            "User-Agent": (
                "MishraNeoDataCollector/1.0 "
                "(Educational LLM Pretraining; +https://github.com/mishra-neo)"
            ),
            "Accept": "application/json, text/plain, */*",
        }

        self.session = requests.Session()
        self.session.headers.update(self.headers)

        # Track unhealthy SearXNG instances to avoid repeatedly waiting on dead endpoints
        self._searxng_failures: Dict[str, int] = {u: 0 for u in self.searxng_urls}
        self._max_instance_failures = 3

        # Initialize Wikipedia API clients lazily per language
        self._wiki_clients: Dict[str, object] = {}
        if wikipediaapi is not None:
            for lang in self.wiki_languages:
                try:
                    self._wiki_clients[lang] = wikipediaapi.Wikipedia(
                        user_agent=self.headers["User-Agent"],
                        language=lang,
                        extract_format=wikipediaapi.ExtractFormat.WIKI,
                    )
                except Exception as exc:
                    self.logger.warning(
                        f"Could not initialize wikipedia-api client for '{lang}': {exc}"
                    )

        self.stats: Dict[str, int] = {
            "SearXNG": 0,
            "DuckDuckGo": 0,
            "Wikipedia": 0,
            "Failed": 0,
        }

    # --- Tier 1: SearXNG ---
    def fetch_from_searxng(self, query: str, language: str = "en") -> Tuple[List[str], str]:
        """Query local or public SearXNG instances with JSON format."""
        if not self.searxng_urls:
            return [], "No SearXNG URLs configured"

        last_error = "All SearXNG instances failed"
        for base_url in self.searxng_urls:
            if self._searxng_failures.get(base_url, 0) >= self._max_instance_failures:
                continue

            endpoint = f"{base_url}/search"
            params = {
                "q": query,
                "format": "json",
                "language": language,
                "safesearch": 1,
            }

            for attempt in range(1, self.max_retries + 1):
                try:
                    resp = self.session.get(endpoint, params=params, timeout=self.timeout)
                    if resp.status_code == 429:
                        last_error = f"{base_url} rate-limited (HTTP 429)"
                        self._searxng_failures[base_url] = self._searxng_failures.get(base_url, 0) + 1
                        break
                    if resp.status_code in (403, 404, 502, 503):
                        last_error = f"{base_url} returned HTTP {resp.status_code}"
                        self._searxng_failures[base_url] = self._searxng_failures.get(base_url, 0) + 1
                        break
                    resp.raise_for_status()

                    data = resp.json()
                    results = data.get("results", [])
                    chunks: List[str] = []
                    for item in results[: self.max_results]:
                        title = clean_text(str(item.get("title", "")))
                        content = clean_text(str(item.get("content", "")))
                        if content:
                            chunk = f"{title}\n{content}" if title else content
                            chunks.append(chunk)

                    if chunks:
                        self._searxng_failures[base_url] = 0
                        return chunks, f"OK ({base_url})"
                    last_error = f"{base_url} returned empty results"
                    break

                except requests.exceptions.Timeout:
                    last_error = f"{base_url} timed out after {self.timeout}s"
                    if attempt == self.max_retries:
                        self._searxng_failures[base_url] = self._searxng_failures.get(base_url, 0) + 1
                except requests.exceptions.RequestException as exc:
                    last_error = f"{base_url} request error: {exc}"
                    self._searxng_failures[base_url] = self._searxng_failures.get(base_url, 0) + 1
                    break
                except ValueError as exc:
                    last_error = f"{base_url} invalid JSON response: {exc}"
                    self._searxng_failures[base_url] = self._searxng_failures.get(base_url, 0) + 1
                    break

                time.sleep(0.5 * attempt)

        return [], last_error

    # --- Tier 2: DuckDuckGo ---
    def fetch_from_duckduckgo(self, query: str, language: str = "en") -> Tuple[List[str], str]:
        """Fallback to DuckDuckGo Search using `duckduckgo-search` (`DDGS`)."""
        if DDGS is None:
            return [], "duckduckgo-search package not installed"

        region = "in-en" if language == "hi" else "wt-wt"
        last_error = "DuckDuckGo returned no usable results"

        for attempt in range(1, self.max_retries + 1):
            try:
                chunks: List[str] = []
                with DDGS(timeout=self.timeout) as ddgs:
                    results = ddgs.text(
                        query,
                        region=region,
                        safesearch="moderate",
                        max_results=self.max_results,
                    )
                    if results:
                        for item in results:
                            title = clean_text(str(item.get("title", "")))
                            body = clean_text(str(item.get("body", "")))
                            if body:
                                chunk = f"{title}\n{body}" if title else body
                                chunks.append(chunk)

                if chunks:
                    return chunks, "OK (DDGS)"
                last_error = "DuckDuckGo returned empty result list"

            except Exception as exc:
                last_error = f"DuckDuckGo error (attempt {attempt}): {exc}"
                err_lower = str(exc).lower()
                if "ratelimit" in err_lower or "429" in err_lower or "202" in err_lower:
                    backoff = 2.0 * attempt + random.uniform(0.3, 1.0)
                    self.logger.warning(
                        f"DuckDuckGo rate limit detected; backing off {backoff:.1f}s..."
                    )
                    time.sleep(backoff)
                    continue
                time.sleep(0.8 * attempt)

        return [], last_error

    # --- Tier 3: Wikipedia ---
    def _wikipedia_search_titles(self, query: str, language: str, limit: int = 3) -> List[str]:
        """Find matching Wikipedia article titles via the MediaWiki search API."""
        api_url = f"https://{language}.wikipedia.org/w/api.php"
        params = {
            "action": "opensearch",
            "search": query,
            "limit": limit,
            "namespace": 0,
            "format": "json",
        }
        try:
            resp = self.session.get(api_url, params=params, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, list) and len(payload) >= 2 and isinstance(payload[1], list):
                return [str(t) for t in payload[1][:limit]]
        except Exception as exc:
            self.logger.debug(f"Wikipedia opensearch failed ({language}): {exc}")
        return []

    def _wikipedia_rest_summary(self, title: str, language: str) -> str:
        """Fetch summary directly from Wikipedia REST API if wikipedia-api is unavailable."""
        encoded = quote(title.replace(" ", "_"), safe="")
        url = f"https://{language}.wikipedia.org/api/rest_v1/page/summary/{encoded}"
        try:
            resp = self.session.get(url, timeout=self.timeout)
            if resp.status_code == 200:
                data = resp.json()
                return clean_text(str(data.get("extract", "")))
        except Exception as exc:
            self.logger.debug(f"Wikipedia REST summary failed for '{title}': {exc}")
        return ""

    def fetch_from_wikipedia(self, query: str, language: str = "en") -> Tuple[List[str], str]:
        """Tertiary fallback using `wikipedia-api` (with MediaWiki search + REST fallback)."""
        langs_to_try = [language] + [l for l in self.wiki_languages if l != language]
        chunks: List[str] = []
        last_error = "Wikipedia returned no matching articles"

        for lang in langs_to_try:
            titles = self._wikipedia_search_titles(query, lang, limit=3)
            if not titles:
                titles = [query]

            wiki_client = self._wiki_clients.get(lang)
            for title in titles:
                try:
                    if wiki_client is not None:
                        page = wiki_client.page(title)  # type: ignore[attr-defined]
                        if page.exists():
                            summary = clean_text(page.summary or "")
                            body = clean_text((page.text or "")[:4000])
                            article = body if len(body) > len(summary) else summary
                            if article:
                                chunks.append(f"{page.title}\n{article}")
                    else:
                        summary = self._wikipedia_rest_summary(title, lang)
                        if summary:
                            chunks.append(f"{title}\n{summary}")
                except Exception as exc:
                    last_error = f"Wikipedia error ({lang}/{title}): {exc}"
                    continue

            if chunks:
                return chunks, f"OK ({lang}.wikipedia.org)"

        return [], last_error

    # --- Orchestrator ---
    def fetch_query(self, query: str, language: str = "en") -> Tuple[List[str], str]:
        """Execute strict 3-tier priority fallback for a single query."""
        # Priority 1: SearXNG
        chunks, msg = self.fetch_from_searxng(query, language=language)
        total_len = sum(len(c) for c in chunks)
        if chunks and total_len >= self.min_chars:
            self.stats["SearXNG"] += 1
            self.logger.info(
                f"[SOURCE: SearXNG]    query='{query}' | chunks={len(chunks)} | chars={total_len} | {msg}"
            )
            return chunks, "SearXNG"

        self.logger.warning(
            f"[FALLBACK 1->2] SearXNG insufficient/failed for '{query}' ({msg}, chars={total_len}). "
            "Switching to DuckDuckGo..."
        )

        # Priority 2: DuckDuckGo
        ddg_chunks, ddg_msg = self.fetch_from_duckduckgo(query, language=language)
        ddg_len = sum(len(c) for c in ddg_chunks)
        if ddg_chunks and ddg_len >= self.min_chars:
            self.stats["DuckDuckGo"] += 1
            self.logger.info(
                f"[SOURCE: DuckDuckGo] query='{query}' | chunks={len(ddg_chunks)} | chars={ddg_len} | {ddg_msg}"
            )
            return ddg_chunks, "DuckDuckGo"

        self.logger.warning(
            f"[FALLBACK 2->3] DuckDuckGo insufficient/failed for '{query}' ({ddg_msg}, chars={ddg_len}). "
            "Switching to Wikipedia..."
        )

        # Priority 3: Wikipedia
        wiki_chunks, wiki_msg = self.fetch_from_wikipedia(query, language=language)
        wiki_len = sum(len(c) for c in wiki_chunks)
        combined_chunks = chunks + ddg_chunks + wiki_chunks
        combined_len = sum(len(c) for c in combined_chunks)

        if wiki_chunks:
            self.stats["Wikipedia"] += 1
            self.logger.info(
                f"[SOURCE: Wikipedia]  query='{query}' | chunks={len(wiki_chunks)} | chars={wiki_len} | {wiki_msg}"
            )
            return combined_chunks, "Wikipedia"

        if combined_chunks and combined_len > 0:
            source_used = "SearXNG" if chunks else "DuckDuckGo"
            self.stats[source_used] += 1
            self.logger.info(
                f"[SOURCE: {source_used} (partial)] query='{query}' | chars={combined_len}"
            )
            return combined_chunks, source_used

        self.stats["Failed"] += 1
        self.logger.error(
            f"[SOURCE: Failed]     query='{query}' | SearXNG={msg} | DDG={ddg_msg} | Wiki={wiki_msg}"
        )
        return [], "Failed"


# ---------------------------------------------------------------------------
# Query Loading & CLI Entrypoint
# ---------------------------------------------------------------------------

def load_queries(queries_file: Optional[str]) -> List[Tuple[str, str, str]]:
    """Load custom queries from a text file (one per line) or use built-in defaults."""
    if not queries_file:
        return list(DEFAULT_QUERIES)

    path = Path(queries_file)
    if not path.exists():
        raise FileNotFoundError(f"Queries file not found: {queries_file}")

    queries: List[Tuple[str, str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # Simple heuristic: Devanagari characters -> Hindi Wikipedia/search hint
        lang = "hi" if any("\u0900" <= ch <= "\u097F" for ch in line) else "en"
        queries.append(("custom", lang, line))
    return queries


def load_config(config_path: str) -> Dict:
    path = Path(config_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mishra Neo 3-Tier Multi-Source Data Collector (SearXNG -> DuckDuckGo -> Wikipedia)"
    )
    parser.add_argument("--config", type=str, default="config.json", help="Path to config.json")
    parser.add_argument("--output", type=str, default=None, help="Output corpus file path (default: corpus.txt)")
    parser.add_argument(
        "--searxng-url",
        type=str,
        action="append",
        default=None,
        help="Add/override SearXNG base URL (repeatable). Also reads SEARXNG_URL env var.",
    )
    parser.add_argument("--queries-file", type=str, default=None, help="Optional file with custom search queries")
    parser.add_argument("--max-queries", type=int, default=None, help="Limit number of queries to run")
    parser.add_argument("--append", action="store_true", help="Append to existing corpus instead of overwriting")
    parser.add_argument(
        "--include-seed",
        action="store_true",
        help="Include a small built-in English/Hinglish/Hindi conversational seed in corpus.txt",
    )
    parser.add_argument("--delay", type=float, default=None, help="Delay in seconds between queries")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})

    output_path = Path(args.output or data_cfg.get("output_path", "corpus.txt"))
    log_path = data_cfg.get("log_path", "logs/data_collector.log")
    logger = setup_logging(log_path)

    # Resolve SearXNG URLs priority: CLI > env var > config.json
    searxng_urls: List[str] = []
    if args.searxng_url:
        searxng_urls.extend(args.searxng_url)
    elif os.environ.get("SEARXNG_URL"):
        searxng_urls.extend(u.strip() for u in os.environ["SEARXNG_URL"].split(",") if u.strip())
    else:
        searxng_urls.extend(data_cfg.get("searxng_urls", ["http://localhost:8080"]))

    queries = load_queries(args.queries_file)
    if args.max_queries is not None and args.max_queries > 0:
        queries = queries[: args.max_queries]

    delay = args.delay if args.delay is not None else float(data_cfg.get("delay_between_queries", 1.2))
    append_mode = args.append or bool(data_cfg.get("append_mode", False))

    collector = MultiSourceCollector(
        searxng_urls=searxng_urls,
        timeout=int(data_cfg.get("request_timeout", 8)),
        min_chars=int(data_cfg.get("min_chars_per_query", 200)),
        max_results=int(data_cfg.get("max_results_per_query", 8)),
        max_retries=int(data_cfg.get("max_retries", 2)),
        wiki_languages=data_cfg.get("wikipedia_languages", ["en", "hi"]),
        logger=logger,
    )

    logger.info("=" * 72)
    logger.info("Mishra Neo Data Collector Starting")
    logger.info(f"Output corpus   : {output_path.resolve()}")
    logger.info(f"Total queries   : {len(queries)}")
    logger.info(f"SearXNG URLs    : {searxng_urls}")
    logger.info(f"DDGS available  : {DDGS is not None}")
    logger.info(f"WikiAPI avail   : {wikipediaapi is not None}")
    logger.info("=" * 72)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen_hashes = set()
    if append_mode and output_path.exists():
        existing_text = output_path.read_text(encoding="utf-8", errors="ignore")
        for block in existing_text.split("\n\n"):
            block = block.strip()
            if block:
                seen_hashes.add(text_fingerprint(block))
        logger.info(f"Loaded {len(seen_hashes)} existing unique blocks for deduplication.")

    mode = "a" if append_mode else "w"
    total_chars = 0
    total_blocks = 0

    try:
        with output_path.open(mode, encoding="utf-8") as fout:
            if args.include_seed:
                for sample in HINGLISH_CONVERSATION_SEED:
                    fp = text_fingerprint(sample)
                    if fp not in seen_hashes:
                        seen_hashes.add(fp)
                        fout.write(sample + "\n\n")
                        total_chars += len(sample)
                        total_blocks += 1
                logger.info(f"Added {len(HINGLISH_CONVERSATION_SEED)} built-in conversational seed samples.")

            for idx, (category, language, query) in enumerate(
                tqdm(queries, desc="Collecting corpus", unit="query"), start=1
            ):
                chunks, _source = collector.fetch_query(query, language=language)
                for chunk in chunks:
                    cleaned = clean_text(chunk)
                    if len(cleaned) < 40:
                        continue
                    fp = text_fingerprint(cleaned)
                    if fp in seen_hashes:
                        continue
                    seen_hashes.add(fp)
                    fout.write(cleaned + "\n\n")
                    total_chars += len(cleaned)
                    total_blocks += 1

                fout.flush()
                if idx < len(queries) and delay > 0:
                    time.sleep(delay + random.uniform(0.0, 0.4))

    except KeyboardInterrupt:
        logger.warning("Interrupted by user. Partial corpus has been safely flushed to disk.")

    file_size_kb = output_path.stat().st_size / 1024 if output_path.exists() else 0.0
    logger.info("=" * 72)
    logger.info("Data Collection Complete!")
    logger.info(f"Source summary  : {collector.stats}")
    logger.info(f"Unique blocks   : {total_blocks}")
    logger.info(f"Characters saved: {total_chars:,}")
    logger.info(f"Corpus file size: {file_size_kb:.2f} KB ({output_path})")
    logger.info("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
