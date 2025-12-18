import requests
from bs4 import BeautifulSoup
import json
import os
import time

BASE_URL = "https://www.shl.com"
CATALOG_URL = "https://www.shl.com/products/product-catalog/"
OUTPUT_FILE = "data/processed/shl_assessments.json"

HEADERS = {
    "User-Agent": "Mozilla/5.0"
}
session = requests.Session()
session.headers.update(HEADERS)

def scrape_single_page(url, retries=3):
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, timeout=60)
            response.raise_for_status()
            break
        except requests.exceptions.ReadTimeout:
            print(f"⚠️ Timeout on {url} (attempt {attempt}/{retries})")
            time.sleep(5 * attempt)
        except requests.exceptions.RequestException as e:
            print(f"❌ Request failed: {e}")
            return []

    else:
        print("❌ Max retries exceeded, skipping page")
        return []

    soup = BeautifulSoup(response.text, "html.parser")

    rows = soup.find_all("tr", attrs={"data-entity-id": True})
    assessments = []

    for row in rows:
        link_tag = row.find("a", href=True)
        if not link_tag:
            continue

        name = link_tag.text.strip()
        link = BASE_URL + link_tag["href"]

        test_types = [
            span.text.strip()
            for span in row.select("span.product-catalogue__key")
        ]

        remote = bool(row.select_one("span.catalogue__circle--yes"))

        assessments.append({
            "assessment_name": name,
            "url": link,
            "test_type": test_types,
            "remote_testing": remote
        })

    return assessments



def scrape_catalog():
    all_results = []
    start = 0
    page_size = 12
    page = 1

    while True:
        url = f"{CATALOG_URL}?start={start}"
        print(f"Scraping page {page} (start={start})...")

        results = scrape_single_page(url)

        if not results:
            print("No more results found. Stopping.")
            break

        all_results.extend(results)

        start += page_size
        page += 1
        time.sleep(2)


    # de-duplicate by URL (important safety check)
    unique = {item["url"]: item for item in all_results}

    return list(unique.values())


if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)

    items = scrape_catalog()
    print(f"\n✅ Total Individual Test Solutions scraped: {len(items)}")

    if len(items) < 377:
        print("⚠️ Warning: Expected ≥ 377 assessments")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)

    print(f"📁 Saved to {OUTPUT_FILE}")
