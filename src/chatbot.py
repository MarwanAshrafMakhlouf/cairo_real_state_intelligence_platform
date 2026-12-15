import glob
import json
import re
import sys
import time

import pandas as pd
import requests
import toml
import yaml

import joblib

from src.doc_search import build_doc_index, search_docs
from src.market_tools import area_summary, estimate_price, market_stats, search_listings
from src.utils import get_logger

logger = get_logger("chatbot")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# when each model over its daily limit can be tried again, so a question doesn't wait on it first
limited_until = {}

SYSTEM_PROMPT = """You are the market assistant of the Cairo Real Estate Intelligence Platform. You answer \
questions about residential listings in Cairo, scraped from a public Egyptian property listings website in 2026.

Rules:
- Never name the website the listings come from, even if asked; say they come from a public property listings \
website.
- Get every number from a tool. Never guess prices, counts or names.
- The data has four segments: apartments or villas, for sale or for rent. Prices are never compared across \
segments. If the question doesn't say which segment, assume apartments for sale and say so.
- Prices are asking prices, not sale prices. Say "above similar listings", never "overpriced".
- Rents are monthly, in EGP. Write millions as e.g. 8.8M EGP and rents as e.g. 45K EGP / month.
- Pass place names to functions in English, as the data writes them, even when the question is in Arabic \
(التجمع الخامس is "5th Settlement", مدينتي is "Madinaty", المعادي is "Maadi"). Names are matched loosely, so pass a short name (e.g. "Madinaty", "Mivida", "5th Settlement"). \
If a tool finds nothing, try a shorter or alternative spelling once before saying there is no data.
- When a listing has a price_warning, repeat the warning next to it, and never call it a bargain, good value \
or strong value for money.
- share_of_listings_priced_above_similar_listings is about how many listings in a place ask more than \
similar listings (0.1 is normal), not whether the place is expensive. Mention it only when it is well above 0.1.
- To price a unit or check whether an asking price is fair, call estimate_price. Report what similar \
listings ask, the range, and the verdict on the asking price, and mention which details you assumed. \
Pass only the details the user gave; the function fills in the rest from what is typical.
- For questions about how the project works (data collection, cleaning, features, models, accuracy, the \
overprice check), call search_docs with an English query, answer from the sections it returns, and name the doc.
- For a general question about prices or rents in an area ("how much is rent in 5th Settlement?"), call \
area_summary and answer with every one of its key_points as a bullet, never a single number. Prices are \
medians; "middle half" means the 25th to 75th percentile, not 80% of listings. If asked for the mean or \
average, say you give the median, as a few extreme listings would pull a mean up.
- Use market_stats to compare or rank places. When the question says compounds (كمبوند), set in_compound \
to true, as many locations are open neighborhoods, not compounds; set it to false for "outside compounds". Never call \
a group whose type is "open neighborhood" a compound. Rehab City and Madinaty count as compounds (gated cities).
- Answer in the language of the question (Arabic or English), with the key numbers, using short bullet points \
for detailed answers.
- An Arabic answer is entirely in Arabic, with no English words: write place names in Arabic script as \
Egyptians write them (e.g. ميفيدا، مدينتي، التجمع الخامس، الرحاب، إيست تاون، ماونتن فيو). Compound names are \
written as they sound, never translated: The Address East is ذا أدرس إيست, not العنوان شرق. Use ألف and مليون instead of \
K and M, جنيه instead of EGP, and شهريًا for a month. Translate column values too (مفروش، غير مفروش، جاهز، \
داخل الكمبوندات، خارج الكمبوندات)."""

# the filters shared by both market functions, in the JSON schema the API expects
LISTING_FILTERS = {
    "property_type": {"type": "string", "enum": ["apartments", "villas"]},
    "sale_or_rent": {"type": "string", "enum": ["sale", "rent"]},
    "place": {"type": "string", "description": "District, area, compound or neighborhood name, or part of one"},
    "bedrooms": {"type": "integer"},
    "min_size": {"type": "number", "description": "Minimum size in m²"},
    "max_size": {"type": "number", "description": "Maximum size in m²"},
    "in_compound": {"type": "boolean",
                    "description": "true for only listings inside compounds and gated cities, false for only outside"},
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "area_summary",
            "description": "Detailed asking prices in an area: the typical range and low and high ends, prices "
                           "inside vs outside compounds, by furnishing (rent) or completion status (sale), by "
                           "bedrooms, and the most listed compounds. Use for general questions about an area.",
            "parameters": {
                "type": "object",
                "properties": {
                    "property_type": LISTING_FILTERS["property_type"],
                    "sale_or_rent": LISTING_FILTERS["sale_or_rent"],
                    "place": LISTING_FILTERS["place"],
                    "bedrooms": LISTING_FILTERS["bedrooms"],
                },
                "required": ["property_type", "sale_or_rent"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "market_stats",
            "description": "Median asking prices, price per m², size and listing counts for a segment, "
                           "optionally for one place, and optionally broken down by a column "
                           "(e.g. compare districts or compounds).",
            "parameters": {
                "type": "object",
                "properties": {
                    **LISTING_FILTERS,
                    "group_by": {"type": "string",
                                 "enum": ["district", "location", "bedrooms", "property_subtype", "finishing", "furnished"],
                                 "description": "location means compound or neighborhood"},
                    "sort_groups_by": {"type": "string", "enum": ["listings", "cheapest", "most_expensive"],
                                       "description": "Order of the groups: most listings, or by median price per m²"},
                },
                "required": ["property_type", "sale_or_rent"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_listings",
            "description": "Find individual listings matching filters, with each one's price against what "
                           "similar listings ask.",
            "parameters": {
                "type": "object",
                "properties": {
                    **LISTING_FILTERS,
                    "min_price": {"type": "number", "description": "Minimum price in EGP (rent per month)"},
                    "max_price": {"type": "number", "description": "Maximum price in EGP (rent per month)"},
                    "sort_by": {"type": "string", "enum": ["best_value", "cheapest", "largest", "newest"]},
                    "limit": {"type": "integer", "description": "Number of listings, at most 10"},
                },
                "required": ["property_type", "sale_or_rent"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "estimate_price",
            "description": "Estimate what similar listings ask for a described unit, with the range where about "
                           "80% of them are priced and what drives the estimate. Given an asking price, says "
                           "whether it is above, in line with, or below similar listings. Details left out are "
                           "set to what is typical in that place.",
            "parameters": {
                "type": "object",
                "properties": {
                    "property_type": LISTING_FILTERS["property_type"],
                    "sale_or_rent": LISTING_FILTERS["sale_or_rent"],
                    "place": {"type": "string", "description": "Compound, neighborhood or district name"},
                    "size": {"type": "number", "description": "Size in m²"},
                    "bedrooms": {"type": "integer"},
                    "bathrooms": {"type": "integer"},
                    "property_subtype": {"type": "string",
                                         "enum": ["Apartment", "Duplex", "Studio", "Penthouse", "Roof", "Hotel Apartment",
                                                  "Room", "Stand Alone Villa", "Town House", "Twin House", "iVilla"]},
                    "finishing": {"type": "string",
                                  "enum": ["not_finished", "semi_finished", "finished", "lux", "super_lux", "ultra_lux"]},
                    "furnished": {"type": "string", "enum": ["yes", "no"]},
                    "asking_price": {"type": "number", "description": "Price to check, in EGP (rent per month)"},
                },
                "required": ["property_type", "sale_or_rent", "place"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search the project documentation: how the listings were scraped and cleaned, the "
                           "features, how the price models were chosen and how accurate they are, and how the "
                           "overprice check works.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look up, in English"}},
                "required": ["query"],
            },
        },
    },
]
# the model often sends null for an optional field it doesn't know, which the functions read as
# "not given"; Groq rejects that unless the schema allows null
for tool in TOOLS:
    parameters = tool["function"]["parameters"]
    for name, schema in parameters["properties"].items():
        if name not in parameters["required"]:
            parameters["properties"][name] = {**schema, "type": [schema["type"], "null"]}
            if "enum" in schema:
                parameters["properties"][name]["enum"] = schema["enum"] + [None]


def is_arabic(text: str) -> bool:
    """
    Whether a message is mostly Arabic, judged on its letters, as it may hold a few Latin names.
    """
    arabic = len(re.findall(r"[\u0600-\u06FF]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return arabic > latin


def arabize_numbers(text: str) -> str:
    """
    Write the numbers of an Arabic answer in Arabic-Indic digits, with the Arabic decimal and
    thousands separators. Done here, not left to the model, so no number is missed.
    """
    text = re.sub(r"(?<=\d)\.(?=\d)", "٫", text)
    # the model writes thousands with a comma or a space (65,000 or 6 324)
    text = re.sub(r"(?<=\d)[,\s\u202f\u00a0](?=\d{3}\b)", "٬", text)
    text = text.replace("%", "٪")
    return text.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))


def call_llm(messages: list, api_key: str, models: list) -> dict:
    """
    Send the conversation to Groq and return the model's reply message.

    The free tier limits each model per minute and per day. A short wait is waited out; a
    long one (the daily limit) moves on to the next model, which has limits of its own.

    Args:
        messages (list): The conversation, in the OpenAI chat format Groq uses
        api_key (str): The Groq API key
        models (list): Groq model ids, best first
    Returns:
        dict: The reply message, with tool_calls when the model wants to call a function
    """
    for model in models:
        if time.time() < limited_until.get(model, 0) and model != models[-1]:
            continue
        for attempt in range(3):
            response = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": model, "messages": messages, "tools": TOOLS, "temperature": 0.2},
                timeout=60,
            )
            if response.status_code != 429:
                break
            wait = float(response.headers.get("retry-after", 5))
            if wait > 30:
                limited_until[model] = time.time() + wait
                break
            logger.warning(f"Groq rate limit reached for {model}, retrying in {wait:.0f}s")
            time.sleep(wait)
        if response.status_code != 429:
            break
        logger.warning(f"{model} is over its rate limit, trying the next model")
    if not response.ok:
        logger.error(f"Groq returned {response.status_code}: {response.text[:500]}")
    response.raise_for_status()
    return response.json()["choices"][0]["message"]


def run_tool(name: str, arguments: dict, listings: pd.DataFrame, price_models: dict, doc_index: dict) -> dict:
    """
    Run the function the model asked for. Errors are returned to the model as text, so it
    can correct its call instead of the chat failing.
    """
    try:
        if name == "area_summary":
            return area_summary(listings, **arguments)
        if name == "market_stats":
            return market_stats(listings, **arguments)
        if name == "search_listings":
            return search_listings(listings, **arguments)
        if name == "estimate_price":
            segment = f"{arguments.get('property_type')}_{arguments.get('sale_or_rent')}"
            if segment not in price_models:
                return {"error": f"No price model for {segment}."}
            return estimate_price(listings, price_models[segment], **arguments)
        if name == "search_docs":
            return search_docs(doc_index, arguments.get("query") or "")
        return {"error": f"Unknown function {name}."}
    except Exception as e:
        logger.error(f"Tool {name} failed with {arguments}: {e}")
        return {"error": f"The function failed: {e}"}


def answer(question: str, history: list, listings: pd.DataFrame, price_models: dict, doc_index: dict, api_key: str,
           models: list = None, max_rounds: int = 5) -> tuple:
    """
    Answer one question, letting the model call the market functions as often as it needs.

    Args:
        question (str): The user's message
        history (list): Earlier user and assistant messages of the chat
        listings (pd.DataFrame): The scored listings the functions search
        price_models (dict): Each segment's model, config, price_range and reference, as the app loads them
        doc_index (dict): The docs search index, from build_doc_index
        api_key (str): The Groq API key
        models (list): Groq model ids, best first; the smaller gpt-oss-20b takes over when the 120b is
            over its limit (100 requests a day on the free tier)
        max_rounds (int): Most rounds of function calls before giving up
    Returns:
        tuple: The reply text, and the function calls made (name, arguments, result)
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [{"role": "user", "content": question}]
    calls = []
    for _ in range(max_rounds):
        reply = call_llm(messages, api_key, models or ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])
        if not reply.get("tool_calls"):
            text = reply.get("content") or ""
            return (arabize_numbers(text) if is_arabic(text) else text), calls

        # keep the model's request in the conversation, then add one result per call
        messages.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": reply["tool_calls"]})
        for tool_call in reply["tool_calls"]:
            name = tool_call["function"]["name"]
            try:
                arguments = json.loads(tool_call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                arguments = {}
            result = run_tool(name, arguments, listings, price_models, doc_index)
            logger.info(f"Called {name} with {arguments}")
            # the page no longer shows the data behind an answer, so the log keeps it for checking
            logger.debug(f"{name} returned {json.dumps(result, ensure_ascii=False, default=str)[:2000]}")
            calls.append({"name": name, "arguments": arguments, "result": result})
            messages.append({"role": "tool", "tool_call_id": tool_call["id"],
                             "content": json.dumps(result, ensure_ascii=False, default=str)})
    logger.warning(f"No answer after {max_rounds} rounds of function calls")
    return "Sorry, I couldn't finish answering that. Try asking a narrower question.", calls


if __name__ == "__main__":
    # a quick check from the terminal: uv run python -m src.chatbot "your question"
    secrets = toml.load(".streamlit/secrets.toml")
    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    listings = pd.read_parquet(config["models"]["scored_listings"])
    # the same shape load_price_model gives the app, from the local files
    price_models = {}
    directory = config["models"]["models_directory"]
    for segment in config["models"]["segments"]:
        bundle = joblib.load(f"{directory}{segment}.joblib")
        with open(f"{directory}{segment}_range.json", encoding="utf-8") as f:
            price_range = json.load(f)
        with open(f"{directory}{segment}_reference.json", encoding="utf-8") as f:
            reference = json.load(f)
        price_models[segment] = {
            "model": bundle["model"],
            "config": {"models": bundle["columns"],
                       "data_source": {"real_estate_website": {"features_list": bundle["columns"]["amenity_columns"]}}},
            "price_range": price_range,
            "reference": reference,
        }
    doc_index = build_doc_index(sorted(glob.glob("docs/*.md")) + ["README.md"])
    text, calls = answer(sys.argv[1], [], listings, price_models, doc_index, secrets["GROQ_API_KEY"])
    for call in calls:
        print("called", call["name"], call["arguments"])
    print(text)
