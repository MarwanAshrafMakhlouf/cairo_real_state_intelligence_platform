# Market Chatbot Architecture

**Author:** Marwan Ashraf
**Last updated:** December 2026

## Overview

The Market Chatbot answers questions about the Cairo listings in Arabic or English. It runs on an open model (`openai/gpt-oss-120b`) served by Groq's free API. The model never answers from memory: every number comes from a function it calls over the scored listings, the price models or the project docs, and the page shows which functions were called and what they returned.

The model can call four functions:

| Function | Answers questions like |
|---|---|
| `market_stats` | "Median rent for villas in Madinaty?", "Which compounds in New Cairo are cheapest per m²?" |
| `search_listings` | "Find 3 bedroom apartments in Mivida under 12M" |
| `estimate_price` | "Is 9M fair for a 150 m² apartment in Madinaty?", "How much should I rent my flat for?" |
| `search_docs` | "How does the overprice check work?", "How accurate is the villa rent model?" |

The docs are searched with TF-IDF rather than embeddings, as a tool the model calls when it needs them. They are a few thousand words, so keyword search finds the right section, and the app needs no embedding model or vector store.

## Architecture Diagram

```mermaid
flowchart TD
    U[User question] --> P["chatbot page<br/>chat history in session state"]
    P --> A["answer()<br/>system prompt + last 6 turns"]
    A --> G["call_llm()<br/>Groq chat completions<br/>with tool schemas"]
    G -->|tool calls| R["run_tool()"]
    R --> MS["market_stats()<br/>search_listings()"]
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
- `call_llm()` - One request to Groq's OpenAI-compatible chat endpoint, made with `requests`, so the app needs no extra SDK. On a rate limit (HTTP 429) it waits as long as Groq asks, up to 30 seconds, and tries again, three times in all
- `run_tool()` - Dispatches a call to its function. A failing call returns its error to the model as text, so the model can fix its arguments instead of the chat breaking

**System prompt.** The rules the model follows:
- Every number comes from a function.
- Segments are never compared with each other.
- Prices are asking prices, worded "above similar listings".
- Rents are monthly.
- Place names are short and retried once with another spelling.
- A listing with a price warning is never called a bargain.
- The answer is in the question's language.

**Tool schemas.** `TOOLS` describes the four functions in JSON schema. The model often sends `null` for an optional field it doesn't know, which Groq rejects against a plain schema, so every optional field also allows `null`. The functions read `None` as "not given".

### Market functions

**Location**: `src/market_tools.py`

**Key Functions**:
- `filter_listings()` - The listings of one segment matching a place and filters. The place is matched loosely: any listing whose district, area or location contains it, ignoring case. Price outliers are left out
- `market_stats()` - Count, median price, quartiles, median price per m² and median size. Can break the results down by district, location, bedrooms, subtype, finishing or furnishing, with up to 10 groups of at least 5 listings. Groups are sorted by listing count, or by cheapest or most expensive per m²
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
- Under each answer, "Data used for this answer" lists each function call with the arguments given and its full result, so every number can be checked.
- If Groq is unreachable or still rate limited, the page says so instead of failing.

## Data Flow

1. The user asks a question on the chatbot page.
2. `answer()` sends the system prompt, the last six messages, the question and the tool schemas to Groq.
3. The model replies with one or more function calls. `run_tool()` runs each one and appends its JSON result.
4. The model is called again with the results. Steps 3 and 4 repeat until it replies with text, at most five times.
5. The page shows the reply and the calls behind it, and stores the question and reply in the session.

## Results

Questions tried during development, with the functions the model chose:

| Question | Calls |
|---|---|
| Median price of a 3 bedroom apartment in Madinaty compared with Rehab | `market_stats` twice, one per place |
| Five compounds in New Cairo with the cheapest price per m² | `market_stats` grouped by location, sorted cheapest |
| Best value villas for rent in New Cairo under 100K a month | `search_listings` by best value; all three carried price warnings, repeated in the answer |
| Is 9M EGP fair for a 150 m² finished apartment in Madinaty? | `estimate_price` with the asking price: in line, similar listings ask 8.2M |
| كم متوسط سعر الإيجار الشهري للشقق في التجمع الخامس؟ | `market_stats` for "5th Settlement", answered in Arabic |
| How accurate is the villa rent model, and why isn't it combined? | `search_docs`, answered from price_models.md |

## Limitations

- **Free tier rate limits.** Groq's free tier limits tokens per minute. Each request carries about 2,500 tokens of prompt and schemas, and a question usually takes two requests, so a few questions a minute can hit the limit. The retry absorbs short waits, and longer ones show a message.
- **Loose place matching.** "Fifth" matches "Fifth Square Compound", not "5th Settlement". The prompt asks the model to retry another spelling once, but a place spelled very differently in the data can be missed.
- **No memory of the data used.** The history keeps only the text of earlier answers, not the function results, so a follow-up that needs earlier numbers calls the function again.
- **Model errors.** The model can still misread a result. The page shows the data behind each answer so it can be checked.

## Configuration

The chatbot reads `GROQ_API_KEY` from `.streamlit/secrets.toml`, through `st.secrets` in the app and `toml` from the terminal. The model id is the `model` argument of `answer()`, `openai/gpt-oss-120b` by default. There is no `config.yaml` section, as the deployed app has no `config.yaml`.

## Running

- In the app: the Market Chatbot page, `uv run streamlit run main.py`
- From the terminal, with the local models: `uv run python -m src.chatbot "your question"`

## Code References

| Component | File | Key Symbols |
|---|---|---|
| Conversation loop | `src/chatbot.py` | `answer()`, `call_llm()`, `run_tool()`, `SYSTEM_PROMPT`, `TOOLS` |
| Market functions | `src/market_tools.py` | `filter_listings()`, `market_stats()`, `search_listings()`, `estimate_price()` |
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
