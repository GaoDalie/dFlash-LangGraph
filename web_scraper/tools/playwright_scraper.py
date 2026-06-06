import asyncio
import os
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup

PROXY = {
    "server": "http://gw.dataimpulse.com:823",
    "username": os.environ.get("PROXY_LOGIN", ""),
    "password": os.environ.get("PROXY_PASSWORD", ""),
}

async def scrape_url(url: str) -> dict:
    print(f"> Scraping {url}...")
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True, proxy=PROXY)
            context = await browser.new_context()
            page = await context.new_page()
            await page.goto(url, timeout=60000, wait_until="domcontentloaded")
            html = await page.content()
            await browser.close()

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "header", "footer", "nav", "aside",
                         "form", "input", "button", "noscript", "iframe", "svg",
                         "canvas", "video", "audio", "picture", "source", "link",
                         "meta", "head", "object", "embed"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        return {"url": url, "content": text[:3000], "error": None}

    except Exception as e:
        print(f"Error scraping {url}: {e}")
        return {"url": url, "content": None, "error": str(e)}


def scrape_urls_sync(urls: list[str]) -> list[dict]:
    return asyncio.run(_scrape_all(urls))


async def _scrape_all(urls: list[str]) -> list[dict]:
    tasks = [scrape_url(url) for url in urls]
    return await asyncio.gather(*tasks)