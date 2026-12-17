from typing import Any
import httpx
from bs4 import BeautifulSoup

INDIA_LOCATION_KEYWORDS = (
    "india",
    "hyderabad",
    "bengaluru",
    "bangalore",
    "pune",
    "mumbai",
    "chennai",
    "gurugram",
    "gurgaon",
    "noida",
    "delhi",
    "kolkata",
)

# Public ATS boards (Greenhouse & Lever) with active India engineering hubs
INDIA_GREENHOUSE_BOARDS = [
    ("razorpaysoftwareprivatelimited", "Razorpay"),
    ("groww", "Groww"),
    ("postman", "Postman"),
    ("browserstack", "BrowserStack"),
    ("databricks", "Databricks"),
    ("mongodb", "MongoDB"),
    ("zscaler", "Zscaler"),
    ("stripe", "Stripe"),
    ("okta", "Okta"),
    ("tekion", "Tekion"),
]

INDIA_LEVER_BOARDS = [
    ("meesho", "Meesho"),
    ("cred", "CRED"),
    ("zeta", "Zeta"),
    ("swiggy", "Swiggy"),
]


def _clean_html(raw_html: str, max_chars: int = 2400) -> str:
    if not raw_html:
        return ""
    text = BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)
    return " ".join(text.split())[:max_chars]


def _is_india_location(location_str: str) -> bool:
    loc = (location_str or "").lower()
    return any(city in loc for city in INDIA_LOCATION_KEYWORDS)


def fetch_india_greenhouse_jobs(
    query: str = "python",
    city_filter: str = "",
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Fetches real India-located jobs directly from public Greenhouse ATS career boards (zero API keys)."""
    terms = [t.lower() for t in query.split() if t.strip()]
    city = city_filter.strip().lower()
    results: list[dict[str, Any]] = []

    for slug, company_name in INDIA_GREENHOUSE_BOARDS:
        if len(results) >= limit:
            break
        try:
            url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"
            resp = httpx.get(url, params={"content": "true"}, timeout=8.0)
            if resp.status_code != 200:
                continue
            for item in resp.json().get("jobs", []):
                loc = (item.get("location") or {}).get("name", "")
                if not _is_india_location(loc):
                    continue
                if city and city not in loc.lower():
                    continue
                title = item.get("title", "")
                desc = _clean_html(item.get("content", ""))
                haystack = f"{title} {desc}".lower()
                if terms and not any(t in haystack for t in terms):
                    continue
                results.append(
                    {
                        "id": f"GH-{item.get('id')}",
                        "source": f"Greenhouse ({company_name})",
                        "title": title,
                        "company": company_name,
                        "location": loc,
                        "apply_url": item.get("absolute_url", ""),
                        "description": desc,
                    }
                )
                if len(results) >= limit:
                    break
        except Exception:
            continue

    return results


def fetch_india_lever_jobs(
    query: str = "python",
    city_filter: str = "",
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Fetches real India-located jobs directly from public Lever ATS career boards (zero API keys)."""
    terms = [t.lower() for t in query.split() if t.strip()]
    city = city_filter.strip().lower()
    results: list[dict[str, Any]] = []

    for slug, company_name in INDIA_LEVER_BOARDS:
        if len(results) >= limit:
            break
        try:
            url = f"https://api.lever.co/v0/postings/{slug}"
            resp = httpx.get(url, params={"mode": "json"}, timeout=8.0)
            if resp.status_code != 200:
                continue
            for item in resp.json():
                cats = item.get("categories") or {}
                loc = cats.get("location", "") or item.get("country", "")
                if not _is_india_location(loc) and item.get("country", "").upper() != "IN":
                    continue
                if city and city not in loc.lower():
                    continue
                title = item.get("text", "")
                desc = _clean_html(item.get("descriptionPlain", "") or item.get("description", ""))
                haystack = f"{title} {desc}".lower()
                if terms and not any(t in haystack for t in terms):
                    continue
                results.append(
                    {
                        "id": f"LVR-{str(item.get('id', len(results)))[:12]}",
                        "source": f"Lever ({company_name})",
                        "title": title,
                        "company": company_name,
                        "location": loc or "India",
                        "apply_url": item.get("hostedUrl", ""),
                        "description": desc,
                    }
                )
                if len(results) >= limit:
                    break
        except Exception:
            continue

    return results


def fetch_india_tech_jobs(
    query: str = "python",
    city_filter: str = "",
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Aggregates live India-located tech openings across Greenhouse & Lever boards (no German/EU noise)."""
    gh_jobs = fetch_india_greenhouse_jobs(query=query, city_filter=city_filter, limit=limit)
    remaining = max(0, limit - len(gh_jobs))
    lever_jobs = (
        fetch_india_lever_jobs(query=query, city_filter=city_filter, limit=remaining)
        if remaining > 0
        else []
    )
    return gh_jobs + lever_jobs


def fetch_from_url_or_text(job_url: str = "", pasted_jd_text: str = "") -> list[dict[str, Any]]:
    """Fetches public job page text if accessible, falling back to pasted LinkedIn JD text."""
    extracted_title = "Target Role (From Link)"
    extracted_company = "LinkedIn / External Posting"
    extracted_desc = pasted_jd_text.strip()

    if job_url.strip():
        try:
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
            resp = httpx.get(job_url.strip(), headers=headers, timeout=8.0, follow_redirects=True)
            if resp.status_code == 200 and "authwall" not in str(resp.url).lower():
                soup = BeautifulSoup(resp.text, "html.parser")
                if soup.title and soup.title.string:
                    extracted_title = soup.title.string.strip()[:90]
                page_text = " ".join(soup.get_text(" ", strip=True).split())
                if len(page_text) > 250 and not extracted_desc:
                    extracted_desc = page_text[:3500]
        except Exception:
            pass

    if not extracted_desc:
        return []

    return [
        {
            "id": "LINK-001",
            "source": "LinkedIn / Direct URL",
            "title": extracted_title,
            "company": extracted_company,
            "location": "India (Specified in JD)",
            "apply_url": job_url.strip() or "https://www.linkedin.com/jobs/",
            "description": extracted_desc,
        }
    ]
