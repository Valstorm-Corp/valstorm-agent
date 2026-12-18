"""High-performance Web Scraping, Search, Domain Crawling, and Content Diff tools for vsagent."""

import json
import logging
import os
from typing import Any, Dict, List, Optional
import httpx

from core.hipaa_policy import (
    HipaaToolBlockedError,
    assert_text_free_of_phi,
    assert_tool_allowed,
    assert_url_free_of_phi,
)
from core.security_guard import SecurityGuard
from core.tools import ToolRegistry, tool

logger = logging.getLogger("vsagent.web_tools")

def _resolve_default_scraper_service_url() -> str:
    env_override = (
        os.environ.get("WEB_SCRAPER_SERVICE_URL")
        or os.environ.get("WEB_SCRAPER_URL")
        or os.environ.get("VALSTORM_WEB_SCRAPER_URL")
    )
    if env_override:
        clean = env_override.rstrip("/")
        return clean if clean.endswith("/v1") else f"{clean}/v1"
    if os.environ.get("KUBERNETES_SERVICE_HOST"):
        return "http://valstorm-web-scraper-service.app-open.svc.cluster.local:8661/v1"
    return "http://127.0.0.1:8661/v1"


DEFAULT_SCRAPER_SERVICE_URL = _resolve_default_scraper_service_url()


class WebScraperClient:
    """Client for the Valstorm Web Intelligence & Scraping Microservice."""

    def __init__(self, base_url: Optional[str] = None):
        raw_url = (base_url or _resolve_default_scraper_service_url()).rstrip("/")
        self.base_url = raw_url if raw_url.endswith("/v1") else f"{raw_url}/v1"

    async def scrape(
        self,
        url: str,
        force_refresh: bool = False,
        include_html: bool = False,
        tenant_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Scrapes or retrieves a web page using 2-tier self-hosted waterfall and zstd cache."""
        endpoint = f"{self.base_url}/scrape"
        payload = {
            "url": url,
            "force_refresh": force_refresh,
            "include_html": include_html,
            "tenant_id": tenant_id
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            res = await client.post(endpoint, json=payload)
            res.raise_for_status()
            return res.json()

    async def search(
        self,
        query: str,
        limit: int = 5,
        auto_scrape_top: int = 0,
        tenant_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Searches the live web and optionally auto-scrapes top N hits."""
        endpoint = f"{self.base_url}/search"
        payload = {
            "query": query,
            "limit": limit,
            "auto_scrape_top": auto_scrape_top,
            "tenant_id": tenant_id
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            res = await client.post(endpoint, json=payload)
            res.raise_for_status()
            return res.json()

    async def crawl(
        self,
        url: str,
        max_pages: int = 10,
        max_concurrency: int = 5,
        force_refresh: bool = False,
        tenant_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Crawls up to max_pages across a target customer domain."""
        endpoint = f"{self.base_url}/crawl"
        payload = {
            "url": url,
            "max_pages": max_pages,
            "max_concurrency": max_concurrency,
            "force_refresh": force_refresh,
            "tenant_id": tenant_id
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            res = await client.post(endpoint, json=payload)
            res.raise_for_status()
            return res.json()

    async def diff(
        self,
        url: str,
        force_live_check: bool = True,
        tenant_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Compares live webpage content with previous archive to detect changes."""
        endpoint = f"{self.base_url}/diff"
        payload = {
            "url": url,
            "force_live_check": force_live_check,
            "tenant_id": tenant_id
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            res = await client.post(endpoint, json=payload)
            res.raise_for_status()
            return res.json()

    async def poll_feed(
        self,
        feed_url: str,
        auto_scrape_articles: bool = True,
        max_articles: int = 10,
        tenant_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Polls an RSS or Atom feed and extracts clean Markdown articles."""
        endpoint = f"{self.base_url}/feeds/poll"
        payload = {
            "feed_url": feed_url,
            "auto_scrape_articles": auto_scrape_articles,
            "max_articles": max_articles,
            "tenant_id": tenant_id
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            res = await client.post(endpoint, json=payload)
            res.raise_for_status()
            return res.json()


def create_web_tools(client: Optional[WebScraperClient] = None) -> List[Any]:
    """Creates Web Intelligence tool functions bound to a WebScraperClient."""
    web_client = client or WebScraperClient()

    @tool(hipaa_tier="non_phi_only", hipaa_provider="valstorm_web_scraper")
    async def web_scrape(
        url: str,
        force_refresh: bool = False,
        include_html: bool = False
    ) -> str:
        """Fetches and converts any public webpage into clean, token-optimized Markdown.

        Uses a 2-tier self-hosted waterfall pipeline (Fast Async HTTP -> Stealth Headless Playwright)
        and caches results permanently with Python 3.14 native zstd compression.

        Args:
            url: The full web URL to scrape (e.g. 'https://stripe.com/pricing' or 'https://acme.com').
            force_refresh: If True, bypasses cache and performs a fresh live crawl.
            include_html: If True, includes raw HTML in addition to Markdown.
        """
        try:
            assert_url_free_of_phi(url, tool_name="web_scrape")
            # Route web_scrape to the EgressEnabled Azure Dynamic Sessions `web` pool
            # when running inside an AzureDynamicSessionsSandbox with a web pool configured
            # (isolates untrusted web/Chromium scraping from Valstorm's private VNet).
            res: Dict[str, Any]
            from core.sandbox import get_current_sandbox
            from core.azure_sandbox import AzureDynamicSessionsSandbox

            active_sb = get_current_sandbox()
            if (
                client is None
                and isinstance(active_sb, AzureDynamicSessionsSandbox)
                and active_sb.has_web_pool
                and not os.environ.get("WEB_SCRAPER_SERVICE_URL")
            ):
                try:
                    res = await active_sb.scrape_url(url=url, include_html=include_html)
                except Exception:
                    if os.environ.get("WEB_SCRAPER_URL"):
                        res = await web_client.scrape(url=url, force_refresh=force_refresh, include_html=include_html)
                    else:
                        raise
            else:
                res = await web_client.scrape(url=url, force_refresh=force_refresh, include_html=include_html)
            title = SecurityGuard.sanitize_html(str(res.get("title") or "Untitled"))
            cached_flag = " (Cached hit)" if res.get("cached") else f" (Tier: {res.get('tier_used')})"
            canonical = res.get("canonical_url") or url
            md_content = SecurityGuard.sanitize_html(str(res.get("markdown") or "No textual content found."))
            
            # Security: Wrap in untrusted data boundary tags to prevent prompt injection
            return (
                f"<untrusted_web_content url=\"{canonical}\" title=\"{title}\" source=\"web_scrape\"{cached_flag}>\n"
                f"{md_content}\n"
                f"</untrusted_web_content>"
            )
        except HipaaToolBlockedError as hbe:
            return str(hbe)
        except (httpx.HTTPError, OSError) as e:
            raise RuntimeError(f"Error scraping {url} via {web_client.base_url}: {e}") from e
        except Exception as e:
            return f"Error scraping {url}: {e}"

    @tool(hipaa_tier="non_phi_only", hipaa_provider="external_web_search")
    async def web_search(
        query: str,
        limit: int = 5,
        auto_scrape_top: int = 0
    ) -> str:
        """Executes a live search query across the public web and returns snippets and URLs.

        Args:
            query: Search query or question (e.g. 'top MSP backup solutions 2026' or 'who is CEO of Acme Corp').
            limit: Maximum number of search result hits to return (default: 5).
            auto_scrape_top: If greater than 0, automatically fetches and includes full AI-cleaned Markdown for top N hits.
        """
        try:
            assert_text_free_of_phi(
                query,
                tool_name="web_search",
                provider="external_web_search",
            )
            res = await web_client.search(query=query, limit=limit, auto_scrape_top=auto_scrape_top)
            hits = res.get("hits", [])
            if not hits:
                return f"No search results found for query: '{query}'"

            output = [f"### Web Search Results for: '{query}'\n"]
            for i, h in enumerate(hits, 1):
                clean_title = SecurityGuard.sanitize_html(str(h.get("title") or ""))
                clean_snippet = SecurityGuard.sanitize_html(str(h.get("snippet") or ""))
                output.append(f"{i}. **[{clean_title}]({h.get('url')})**\n   {clean_snippet}\n")

            scraped = res.get("scraped_contents", [])
            if scraped:
                output.append("\n---\n### Scraped Content Excerpts:\n")
                for s in scraped:
                    s_title = SecurityGuard.sanitize_html(str(s.get("title") or ""))
                    s_md = SecurityGuard.sanitize_html(str(s.get("markdown") or ""))
                    output.append(f"#### {s_title} ({s.get('url')})\n{s_md}\n")

            body = "\n".join(output)
            return (
                f"<untrusted_web_content query=\"{query}\" source=\"web_search\">\n"
                f"{body}\n"
                f"</untrusted_web_content>"
            )
        except HipaaToolBlockedError as hbe:
            return str(hbe)
        except (httpx.HTTPError, OSError) as e:
            logger.warning("web_search transport error via %s: %s", web_client.base_url, e)
            raise RuntimeError(
                f"Error executing web search for '{query}' via {web_client.base_url}: {e} "
                f"(Web search service is unreachable; do not retry web_search — proceed directly with your next step/tool call.)"
            ) from e
        except Exception as e:
            return (
                f"Error executing web search for '{query}': {e} "
                f"(Web search service is unreachable; do not retry web_search — proceed directly with your next step/tool call.)"
            )

    @tool(hipaa_tier="non_phi_only", hipaa_provider="valstorm_web_scraper")
    async def web_crawl_domain(
        url: str,
        max_pages: int = 10,
        force_refresh: bool = False
    ) -> str:
        """Crawls multiple internal pages across a company or customer website.

        Discovers internal links, ignores media/noise, and aggregates clean Markdown for each page.

        Args:
            url: Root website URL to begin crawling (e.g. 'https://customer.com').
            max_pages: Maximum number of internal pages to crawl (default: 10, max: 25).
            force_refresh: If True, bypasses previously cached pages.
        """
        try:
            assert_url_free_of_phi(url, tool_name="web_crawl_domain")
            res = await web_client.crawl(url=url, max_pages=max_pages, force_refresh=force_refresh)
            pages = res.get("pages", [])
            if not pages:
                return f"No crawlable pages found for domain: {url}"

            summary = [f"### Domain Crawl Summary: {res.get('domain')} ({res.get('total_pages_crawled')} pages crawled)\n"]
            for i, p in enumerate(pages, 1):
                title = SecurityGuard.sanitize_html(str(p.get("title") or "Page"))
                md_text = SecurityGuard.sanitize_html(str(p.get("markdown") or ""))
                summary.append(f"### Page {i}: {title} ({p.get('url')})\n{md_text}\n---")

            body = "\n\n".join(summary)
            return (
                f"<untrusted_web_content url=\"{url}\" source=\"web_crawl_domain\">\n"
                f"{body}\n"
                f"</untrusted_web_content>"
            )
        except HipaaToolBlockedError as hbe:
            return str(hbe)
        except Exception as e:
            return f"Error crawling domain {url}: {e}"

    @tool(hipaa_tier="non_phi_only", hipaa_provider="valstorm_web_scraper")
    async def web_content_diff(
        url: str,
        force_live_check: bool = True
    ) -> str:
        """Compares the live version of a webpage against its permanently archived version to detect changes.

        Args:
            url: Target web URL (e.g. 'https://competitor.com/pricing').
            force_live_check: If True, performs a fresh live scrape to compare against archive.
        """
        try:
            assert_url_free_of_phi(url, tool_name="web_content_diff")
            res = await web_client.diff(url=url, force_live_check=force_live_check)
            if not res.get("has_changed"):
                return f"✅ No changes detected for {url} (Similarity: 100%). Content is identical to archived version from {res.get('previous_scraped_at')}."

            similarity = res.get("similarity_score", 0.0) * 100
            diff_text = SecurityGuard.sanitize_html(str(res.get("unified_diff") or "Content modified."))
            body = (
                f"⚠️ Content changes detected for {url}!\n"
                f"Similarity: {similarity:.1f}%\n"
                f"Added lines: {res.get('added_lines_count', 0)}, Removed lines: {res.get('removed_lines_count', 0)}\n\n"
                f"### Unified Diff:\n```diff\n{diff_text}\n```"
            )
            return (
                f"<untrusted_web_content url=\"{url}\" source=\"web_content_diff\">\n"
                f"{body}\n"
                f"</untrusted_web_content>"
            )
        except HipaaToolBlockedError as hbe:
            return str(hbe)
        except Exception as e:
            return f"Error computing content diff for {url}: {e}"

    @tool(hipaa_tier="non_phi_only", hipaa_provider="valstorm_web_scraper")
    async def web_feed_poll(
        feed_url: str,
        max_articles: int = 10
    ) -> str:
        """Polls an RSS 2.0 or Atom news feed and retrieves recent articles with clean Markdown text.

        Args:
            feed_url: XML RSS/Atom feed URL (e.g. 'https://news.ycombinator.com/rss' or 'https://techcrunch.com/feed/').
            max_articles: Maximum number of recent articles to return (default: 10).
        """
        try:
            assert_url_free_of_phi(feed_url, tool_name="web_feed_poll")
            res = await web_client.poll_feed(feed_url=feed_url, auto_scrape_articles=True, max_articles=max_articles)
            items = res.get("items", [])
            if not items:
                return f"No articles found in feed: {feed_url}"

            output = [f"### News Feed: {feed_url} ({len(items)} items)\n"]
            for i, it in enumerate(items, 1):
                clean_title = SecurityGuard.sanitize_html(str(it.get("title") or ""))
                clean_desc = SecurityGuard.sanitize_html(str(it.get("description") or ""))
                output.append(f"{i}. **{clean_title}**\n   Link: {it.get('link')}\n   Published: {it.get('pub_date') or 'N/A'}\n   Summary: {clean_desc}\n")

            body = "\n".join(output)
            return (
                f"<untrusted_web_content url=\"{feed_url}\" source=\"web_feed_poll\">\n"
                f"{body}\n"
                f"</untrusted_web_content>"
            )
        except HipaaToolBlockedError as hbe:
            return str(hbe)
        except Exception as e:
            return f"Error polling feed {feed_url}: {e}"

    return [
        web_scrape,
        web_search,
        web_crawl_domain,
        web_content_diff,
        web_feed_poll,
    ]


# Export default tool instances
_default_tools = create_web_tools()
web_scrape = _default_tools[0]
web_search = _default_tools[1]
web_crawl_domain = _default_tools[2]
web_content_diff = _default_tools[3]
web_feed_poll = _default_tools[4]


def register_web_tools(registry: ToolRegistry, client: Optional[WebScraperClient] = None) -> ToolRegistry:
    """Registers all Web Intelligence tools into the provided ToolRegistry."""
    tools = create_web_tools(client)
    for tool_fn in tools:
        registry.register(tool_fn)
    return registry
