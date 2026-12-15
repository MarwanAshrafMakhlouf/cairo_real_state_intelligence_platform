# Market Chatbot Architecture

**Author:** Marwan Ashraf
**Last updated:** December 2026

## Overview

The Market Chatbot answers questions about the Cairo listings in Arabic or English. It runs on an open model (`openai/gpt-oss-120b`) served by Groq's free API. The model never answers from memory: every number comes from a function it calls over the scored listings, the price models or the project docs. The page shows only the answer; each call and its result are written to `logs/chatbot.log`, so an answer can be checked.

The model can call five functions:

| Function | Answers questions like |
|---|---|
| `area_summary` | "How much is rent in 5th Settlement?", "كم سعر الشقق في المعادي؟" |
| `market_stats` | "Which compounds in New Cairo are cheapest per m²?", "Rent outside compounds in New Cairo?" |
| `search_listings` | "Find 3 bedroom apartments in Mivida under 12M" |
| `estimate_price` | "Is 9M fair for a 150 m² apartment in Madinaty?", "How much should I rent my flat for?" |
| `search_docs` | "How does the overprice check work?", "How accurate is the villa rent model?" |

A broad area gets a detailed answer, not one number, because one median hides most of the market. In 5th Settlement, apartment rents have a median of 65K a month, but 25K outside compounds against 70K inside, and 45K unfurnished against 80K furnished. With these splits from our own 71,000 listings, a web search was not needed to back answers up.

The docs are searched with TF-IDF rather than embeddings, as a tool the model calls when it needs them. They are a few thousand words, so keyword search finds the right section, and the app needs no embedding model or vector store.

## Architecture Diagram

```mermaid
flowchart TD
    U[User question] --> P["chatbot page<br/>chat history in session state"]
    P --> A["answer()<br/>system prompt + last 6 turns"]
    A --> G["call_llm()<br/>Groq chat completions<br/>with tool schemas"]
    G -->|tool calls| R["run_tool()"]
    R --> MS["area_summary()<br/>market_stats()<br/>search_listings()"]
    R --> EP["estimate_price()"]
    R --> SD["search_docs()"]
    MS --> L[(scored listings)]
    EP --> L
    EP --> M[(segment price models<br/>ranges, typical listings)]
    SD --> D[(doc sections<br/>TF-IDF index)]
    R -->|results as JSON| G
    G -->|final text| P
    HF[(Hugging Face<br/>models/)] --> L
    HF --> M
    DOCS[docs/*.md, README.md] --> D
```

## Components

### Conversation loop

**Location**: `src/chatbot.py`

**Key Functions**:
- `answer()` - Sends the system prompt, the recent history and the question to the model. While the model asks for functions, it runs them, adds each result to the conversation and asks again, up to five rounds. Returns the reply and the list of calls made
- `call_llm()` - One request to Groq's OpenAI-compatible chat endpoint, made with `requests`, so the app needs no extra SDK. It tries the models in order, `openai/gpt-oss-120b` then the smaller `openai/gpt-oss-20b`, which has its own limits. On a rate limit (HTTP 429), a wait of up to 30 seconds is waited out, three times at most. A longer wait means the model's daily limit is used up, so it goes on to the next model. It also remembers until when that model is limited, in `limited_until`, so later questions skip it
- `run_tool()` - Dispatches a call to its function. A failing call returns its error to the model as text, so the model can fix its arguments instead of the chat breaking

**System prompt.** The rules the model follows:
- Every number comes from a function.
- Segments are never compared with each other.
- Prices are asking prices, worded "above similar listings".
- Rents are monthly.
- Place names are short and retried once with another spelling.
- A listing with a price warning is never called a bargain.
- A general question about an area goes to `area_summary`, and every one of its key points is in the answer.
- Asked for a mean, the model explains that it gives the median.
- The answer is in the question's language.

**Tool schemas.** `TOOLS` describes the five functions in JSON schema. The model often sends `null` for an optional field it doesn't know, which Groq rejects against a plain schema, so every optional field also allows `null`. The functions read `None` as "not given".

### Arabic answers

**Functions**: `is_arabic()`, `arabize_numbers()`

An Arabic question gets an answer entirely in Arabic:
- **Words:** the prompt asks for no English words. Place names are written in Arabic script as Egyptians write them, and compound names as they sound, never translated: The Address East is ذا أدرس إيست, not العنوان شرق. ألف and مليون replace K and M, جنيه replaces EGP, and column values such as furnishing are translated.
- **Names in functions:** the model still passes English names to the functions (التجمع الخامس becomes "5th Settlement"), as the data writes them.
- **Numbers:** `arabize_numbers()` rewrites them in code rather than relying on the model, so none is missed. It uses Arabic-Indic digits, ٫ for decimals and ٬ for thousands (whether the model wrote a comma or a space), and ٪ for percent: 65,000 becomes ٦٥٬٠٠٠.
- **Detection:** `is_arabic()` counts Arabic against Latin letters, so a message with a few Latin names still counts as Arabic.

### Market functions

**Location**: `src/market_tools.py`

**Key Functions**:
- `filter_listings()` - The listings of one segment matching a place and filters, optionally only inside or outside compounds (`in_compound`, from `is_compound`; see [feature_engineering.md](feature_engineering.md)). An exact district, area or location name wins, so "Maadi" is Maadi and not also Zahraa Al Maadi or Shorouk's Maadi View; otherwise any name containing the place matches, ignoring case. Price outliers are left out
- `area_summary()` - The detailed picture of an area:
  - the median, the middle half (25th to 75th percentile), and the low and high ends (10th and 90th);
  - prices inside vs outside compounds;
  - by furnishing for rentals, or by completion status (ready vs off-plan) for sales;
  - by bedrooms;
  - the five most listed compounds.

  Groups need at least 5 listings. It also writes its main points as ready sentences (`key_points`), as the model otherwise tends to shorten the summary to one number. It adds notes when most listings are in compounds, or when few are outside them.
- `market_stats()` - Count, median price, quartiles, median price per m² and median size. Can break the results down by district, location, bedrooms, subtype, finishing or furnishing, with up to 10 groups of at least 5 listings. Groups are sorted by listing count, or by cheapest or most expensive per m². Grouped by location, each group carries its `type`, "compound" or "open neighborhood". Asked for the cheapest compounds, the model otherwise sometimes listed open neighborhoods such as Al Narges
- `search_listings()` - Individual listings, sorted by best value (furthest below similar listings), cheapest, largest or newest. A listing more than 40% below similar listings carries a `price_warning`: such prices are as often a down payment or a bait price as a bargain
- `estimate_price()` - Prices a described unit:
  - Matches the place to the best-covered location containing the name, preferring an exact match.
  - Fills the details the user didn't give. Size and rooms come from that location's median, the categories from the segment's typical listing.
  - Calls `predict_range()` for the estimate and range, and `explain_listing()` for the main drivers.
  - Given an asking price, returns the same verdict as the estimator page: above, in line with, or below similar listings.

Each result reports its `share_of_listings_priced_above_similar_listings` with the typical value, 0.1, next to it. Without that reference, the model read a share of 0.13 as "this place is expensive".

### Doc search

**Location**: `src/doc_search.py`

**Key Functions**:
- `load_doc_sections()` - Splits each markdown file into sections at its level 1 to 3 headings. A subsection's title keeps its parent heading. Mermaid diagrams and sections under 15 words are dropped
- `build_doc_index()` - Fits a TF-IDF vectorizer (words and word pairs, English stop words removed) on each section's doc name, title and text
- `search_docs()` - Returns the three best sections, each cut to 2,000 characters so a reply stays within the free tier's token limit

The docs are in English, so the model passes an English query even for an Arabic question.

### Chatbot page

**Location**: `src/app/pages/chatbot.py`, with `load_doc_index()` in `src/app/data_loader.py`

- Loads the scored listings, the four price models (the same cached loaders as the estimator page) and the doc index once per server.
- Keeps the conversation in `st.session_state`. Only the last six messages go to the model, which is enough for follow-ups like "And for sale?" and keeps each request small.
- Shows example questions before the first message, and a "Clear chat" button after it.
- Shows Arabic messages, the user's and the chatbot's, right to left. Without it, lines that mix in a number or a name come out scrambled.
- Shows only the answer. Each call, with its arguments, is logged at info level, and the first 2,000 characters of its result at debug level, to `logs/chatbot.log`.
- If Groq is unreachable or still rate limited, the page says so instead of failing.

## Data Flow

1. The user asks a question on the chatbot page.
2. `answer()` sends the system prompt, the last six messages, the question and the tool schemas to Groq.
3. The model replies with one or more function calls. `run_tool()` runs each one and appends its JSON result.
4. The model is called again with the results. Steps 3 and 4 repeat until it replies with text, at most five times.
5. The page shows the reply and stores the question and reply in the session; the calls behind it go to the log.

## Results

Questions tried during development, with the functions the model chose:

| Question | Calls |
|---|---|
| Median price of a 3 bedroom apartment in Madinaty compared with Rehab | `market_stats` twice, one per place |
| Five compounds in New Cairo with the cheapest price per m² | `market_stats` grouped by location, sorted cheapest |
| Best value villas for rent in New Cairo under 100K a month | `search_listings` by best value; all three carried price warnings, repeated in the answer |
| Is 9M EGP fair for a 150 m² finished apartment in Madinaty? | `estimate_price` with the asking price: in line, similar listings ask 8.2M |
| What is the mean rent of apartments in 5th Settlement? | `area_summary`: median 65K, middle half 40K-85K, 25K outside compounds against 70K inside, furnished 80K against 45K, by bedrooms, top compounds, and a note that 87% are in compounds |
| كم متوسط إيجار الشقق في التجمع الخامس؟ | `area_summary`, the same points in Arabic |
| Cheapest 2 bedroom rentals outside compounds in New Cairo | `market_stats` with `in_compound` false, grouped by location, sorted cheapest |
| How accurate is the villa rent model, and why isn't it combined? | `search_docs`, answered from price_models.md |

## Limitations

- **Free tier rate limits.** Groq's free tier limits each model per minute and per day: `openai/gpt-oss-120b` allows 100 requests a day. A question usually takes two or three requests, so the 120b answers about 30 to 50 questions a day for the whole app. After that, the smaller 20b takes over; it misses more of the summary's points and words things more loosely. When both are out, the page shows a message. Groq's paid tier lifts these limits.
- **Loose place matching.** "Fifth" matches "Fifth Square Compound", not "5th Settlement". The prompt asks the model to retry another spelling once, but a place spelled very differently in the data can be missed.
- **Arabic wording.** The Arabic answers carry the right numbers, but the model sometimes picks a loose term, such as "quarters" for the 10th and 90th percentiles, or writes a number as words and digits (١١٧ ألف ٦٠٥).
- **No memory of the data used.** The history keeps only the text of earlier answers, not the function results, so a follow-up that needs earlier numbers calls the function again.
- **Model errors.** The model can still misread a result. The data behind each answer is in `logs/chatbot.log` for checking.

## Configuration

The chatbot reads `GROQ_API_KEY` from `.streamlit/secrets.toml`, through `st.secrets` in the app and `toml` from the terminal. The model ids are the `models` argument of `answer()`, `openai/gpt-oss-120b` then `openai/gpt-oss-20b` by default. There is no `config.yaml` section, as the deployed app has no `config.yaml`.

## Running

- In the app: the Market Chatbot page, `uv run streamlit run main.py`
- From the terminal, with the local models: `uv run python -m src.chatbot "your question"`

## Code References

| Component | File | Key Symbols |
|---|---|---|
| Conversation loop | `src/chatbot.py` | `answer()`, `call_llm()`, `run_tool()`, `SYSTEM_PROMPT`, `TOOLS`, `limited_until` |
| Arabic answers | `src/chatbot.py`, `src/app/pages/chatbot.py` | `is_arabic()`, `arabize_numbers()`, `show_message()` |
| Market functions | `src/market_tools.py` | `filter_listings()`, `area_summary()`, `summarize_prices()`, `market_stats()`, `search_listings()`, `estimate_price()` |
| Doc search | `src/doc_search.py` | `load_doc_sections()`, `build_doc_index()`, `search_docs()` |
| App loading | `src/app/data_loader.py` | `load_scored_listings()`, `load_price_model()`, `load_doc_index()` |
| Page | `src/app/pages/chatbot.py` | - |

## Glossary

| Term | Definition |
|---|---|
| Function calling | The model replies with a function name and arguments instead of text; the app runs it and sends back the result |
| Tool schema | The JSON description of a function's arguments that tells the model how to call it |
| RAG | Retrieval-augmented generation: looking up relevant text (here, doc sections) and giving it to the model to answer from |
| TF-IDF | A word-weighting that scores a section higher for words that are frequent in it but rare across the docs |
| Price warning | A note on a listing more than 40% below similar listings, whose price may be wrong |
