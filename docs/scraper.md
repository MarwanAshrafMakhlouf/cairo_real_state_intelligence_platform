# Scraper Architecture

**Last updated:** December 2026

## Overview

`src/scraper.py` scrapes the full details of each property listing. It reads the links CSV produced by the link harvester (`src/scrape_links.py`), fetches every listing page, extracts its fields, and appends the results to a raw CSV in batches of 1,000. A checkpoint file records how far it got, so a stopped run resumes where it left off.

The site blocks plain HTTP clients at times, so pages are fetched in two stages: a fast `curl_cffi` request that impersonates Chrome, and a Selenium browser as the fallback when the response looks like a bot challenge.

## Architecture Diagram

```mermaid
flowchart TD
    A[(links CSV)] --> B["main()"]
    K[(checkpoint.json)] -->|resume index| B
    B --> C["get_page_data()<br/>retry wrapper"]
    C --> D["SmartScraper.get_html()"]
    D --> E{"curl_cffi<br/>response valid?"}
    E -->|yes| F[HTML]
    E -->|no| G["Selenium fallback<br/>(cookies copied back)"]
    G --> F
    F --> H{"property_not_available()"}
    H -->|sold or removed| I["row with seller_name<br/>Sold/Unavailable"]
    H -->|available| J["extractors:<br/>basic info, highlights,<br/>details, features, description"]
    I --> L[batch of rows]
    J --> L
    L -->|every 1,000 rows| M[(raw listings CSV)]
    L -->|every 1,000 rows| K
    J -->|extraction failed| N[(skipped links CSV)]
```

## Components

### SmartScraper

**Purpose**: Fetches a page's HTML, trying the fast path first and falling back to a real browser.

**Location**: `src/scraper.py`

**Key Methods**:
- `get_html()` - Main entry point. Builds the full URL, tries `curl_cffi`, falls back to Selenium, and copies the Selenium cookies into the `curl_cffi` session so later requests can use the fast path again
- `try_requests_first()` - Sends a `curl_cffi` request with Chrome 120 impersonation and realistic headers. The response is used only if it is longer than 50,000 characters; anything shorter, including challenge pages that mention "humbucker" or "challenge", returns nothing and triggers the fallback
- `use_selenium_fallback()` - Starts Chrome once (with automation flags hidden) and reuses it for every later fallback
- `get_realistic_headers()` - Headers matching a real Chrome on Windows, with a referer when one is given
- `format_url()` - Prepends the base URL unless the slug is already a full URL
- `scrape_single_page()` / `scrape_multiple_pages()` - Return parsed BeautifulSoup pages; the multi-page version waits 2 seconds between pages and sends the previous page as referer
- `close()` - Quits the browser if one was opened

**Interactions**:
- Receives input from: `get_page_data()`, and `get_multiple_pages()` in the scraping notebook
- Sends output to: the extraction functions

### Page fetching and retries

**Purpose**: Wraps `SmartScraper` with retries and polite delays.

**Location**: `src/scraper.py`

**Key Functions**:
- `get_page_data()` - Tries up to 5 times, waiting 5 seconds after each failure and 1 to 3 seconds after every attempt. Returns nothing after the last failure
- `property_not_available()` - Detects listings marked sold or removed. These are still saved, with `seller_name` set to `Sold/Unavailable` and no other scraped fields

### Extraction functions

**Purpose**: Turn a parsed page into a dict of fields. Each one returns the updated dict, or an empty dict on failure, which `main()` treats as a failed extraction.

**Location**: `src/scraper.py`

| Function | Extracts |
|---|---|
| `extract_basic_info()` | Price, listing date, seller name |
| `highlights_extractor()` | Key-value highlights such as bedrooms, bathrooms, area and property subtype |
| `details_extractor()` | Key-value details such as payment option, floor level and furnishing |
| `additional_features_extractor()` | Amenities: `True` if listed on the page, `False` if absent |
| `get_description()` | The listing description text |

`standardize_date()` is called by `extract_basic_info()` to turn relative dates ("3 days ago", "yesterday") into `MM-DD-YYYY`.

`extract_basic_info()` takes its arguments as `(soup, page_data, config)`; the other three extractors take `(config, page_data, soup)`.

### Persistence

**Purpose**: Write batches to disk and remember progress.

**Location**: `src/scraper.py`

**Key Functions**:
- `save_checkpoint()` / `load_checkpoint()` - Write and read the index of the next link to process
- `safe_append_to_csv()` - Appends a batch to the output CSV. If the batch has columns the file does not have yet, it rewrites the file with those columns added as empty before appending

### main()

**Purpose**: Runs the whole scrape.

**Location**: `src/scraper.py`

Loads `config.yaml`, reads the links CSV, and resumes from the checkpoint if there is one. For each link it fetches the page, runs the extractors, and adds the location fields carried in the links CSV (title, property type, sale or rent, city, district, area, neighborhood). Every 1,000 rows it writes the batch, saves the checkpoint, writes any skipped links, and pauses for 10 to 15 seconds. On an error or a keyboard interrupt it flushes the current batch, saves the checkpoint and stops.

## Data Flow

1. `scrape_links.py` writes one row per listing: its link plus the location and segment it was found under.
2. `main()` walks that CSV from the checkpoint index onward.
3. Each link is fetched through `get_page_data()` and `SmartScraper`.
4. The page is checked for a sold marker, then parsed by the extractors into one dict per listing, starting from the empty schema in `fields`.
5. Rows collect in memory and are appended to the raw CSV every 1,000 rows, together with the checkpoint.
6. The raw CSV is the input of the cleaning pipeline (see [data_cleaning.md](data_cleaning.md)).

## Configuration

Everything comes from `config.yaml` at the repository root, which is not in git.

| Key | Used for |
|---|---|
| `data_source.file_paths.links_file` | Input links CSV |
| `data_source.file_paths.OUTPUT_FILE` | Output raw listings CSV |
| `data_source.file_paths.CHECKPOINT_FILE` | Checkpoint JSON |
| `data_source.file_paths.corrupted_links_file` | Skipped links CSV |
| `data_source.real_estate_website.base_url` | Prefix for listing slugs |
| `data_source.real_estate_website.selectors` | CSS selectors for every extracted part of the page |
| `data_source.real_estate_website.fields` | The empty schema each listing starts from |
| `data_source.real_estate_website.features_list` | Amenities set to `False` when not listed |

The selectors are the site's obfuscated class names. When extraction starts failing, check them first.

## Running

`scraper.py` defines `main()` but never calls it, so it is run from the repository root with `uv run python -c "from src.scraper import main; main()"`. It is long-running and hits the live site.

## Known Issues

- **Failed listings are not retried.** When a page cannot be fetched, or an extractor fails, `main()` sets the start index back to the current listing and continues, but the loop has already moved on, so the listing is skipped. A failed fetch also pauses the run for 30 minutes first. For extractor failures, the first three are not written to the skipped links file.
- **The checkpoint is not cleared at the end.** The final log says the checkpoint was cleared, but the file keeps the last saved index, so a new run resumes from there and appends the last partial batch again.

## Code References

| Component | File | Key Symbols |
|---|---|---|
| Fetching | `src/scraper.py` | `SmartScraper`, `get_html()`, `try_requests_first()`, `use_selenium_fallback()` |
| Retries | `src/scraper.py` | `get_page_data()`, `property_not_available()` |
| Extraction | `src/scraper.py` | `extract_basic_info()`, `highlights_extractor()`, `details_extractor()`, `additional_features_extractor()`, `get_description()`, `standardize_date()` |
| Persistence | `src/scraper.py` | `save_checkpoint()`, `load_checkpoint()`, `safe_append_to_csv()` |
| Orchestration | `src/scraper.py` | `main()` |
| Input links | `src/scrape_links.py` | `main()` |
| Exploration | `notebooks/scraper.ipynb` | `get_multiple_pages()` |
| Logger | `src/utils.py` | `get_logger()` |

## Glossary

| Term | Definition |
|---|---|
| Slug | The part of a listing URL after the base URL |
| Challenge page | A short anti-bot page returned instead of the listing |
| Fallback | Loading the page in a real Chrome through Selenium when the fast request fails |
| Checkpoint | `checkpoint.json`, holding the index of the next link to scrape |
| Skipped links | Listings whose extraction failed, written to `corrupted_links_file` |
