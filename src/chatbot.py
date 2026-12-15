import json
import sys
import time

import pandas as pd
import requests
import toml
import yaml

from src.market_tools import market_stats, search_listings
from src.utils import get_logger

logger = get_logger("chatbot")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

SYSTEM_PROMPT = """You are the market assistant of the Cairo Real Estate Intelligence Platform. You answer \
questions about residential listings in Cairo, scraped from dubizzle.com.eg in 2026.

Rules:
- Get every number from a tool. Never guess prices, counts or names.
- The data has four segments: apartments or villas, for sale or for rent. Prices are never compared across \
segments. If the question doesn't say which segment, assume apartments for sale and say so.
- Prices are asking prices, not sale prices. Say "above similar listings", never "overpriced".
- Rents are monthly, in EGP. Write millions as e.g. 8.8M EGP and rents as e.g. 45K EGP / month.
- Place names are matched loosely, so pass a short name (e.g. "Madinaty", "Mivida", "5th Settlement"). \
If a tool finds nothing, try a shorter or alternative spelling once before saying there is no data.
- When a listing has a price_warning, repeat the warning next to it, and never call it a bargain, good value \
or strong value for money.
- share_of_listings_priced_above_similar_listings is about how many listings in a place ask more than \
similar listings (0.1 is normal), not whether the place is expensive. Mention it only when it is well above 0.1.
- Answer in the language of the question (Arabic or English), briefly, with the key numbers."""

# the filters shared by both market functions, in the JSON schema the API expects
LISTING_FILTERS = {
    "property_type": {"type": "string", "enum": ["apartments", "villas"]},
    "sale_or_rent": {"type": "string", "enum": ["sale", "rent"]},
    "place": {"type": "string", "description": "District, area, compound or neighborhood name, or part of one"},
    "bedrooms": {"type": "integer"},
    "min_size": {"type": "number", "description": "Minimum size in m²"},
    "max_size": {"type": "number", "description": "Maximum size in m²"},
}

TOOLS = [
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
]


def call_llm(messages: list, api_key: str, model: str) -> dict:
    """
    Send the conversation to Groq and return the model's reply message.

    Args:
        messages (list): The conversation, in the OpenAI chat format Groq uses
        api_key (str): The Groq API key
        model (str): The Groq model id
    Returns:
        dict: The reply message, with tool_calls when the model wants to call a function
    """
    # the free tier limits tokens per minute, so wait as long as Groq asks and try again
    for attempt in range(3):
        response = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model, "messages": messages, "tools": TOOLS, "temperature": 0.2},
            timeout=60,
        )
        if response.status_code != 429:
            break
        wait = min(float(response.headers.get("retry-after", 5)), 30)
        logger.warning(f"Groq rate limit reached, retrying in {wait:.0f}s")
        time.sleep(wait)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]


def run_tool(name: str, arguments: dict, listings: pd.DataFrame) -> dict:
    """
    Run the function the model asked for. Errors are returned to the model as text, so it
    can correct its call instead of the chat failing.
    """
    try:
        if name == "market_stats":
            return market_stats(listings, **arguments)
        if name == "search_listings":
            return search_listings(listings, **arguments)
        return {"error": f"Unknown function {name}."}
    except Exception as e:
        logger.error(f"Tool {name} failed with {arguments}: {e}")
        return {"error": f"The function failed: {e}"}


def answer(question: str, history: list, listings: pd.DataFrame, api_key: str,
           model: str = "openai/gpt-oss-120b", max_rounds: int = 5) -> tuple:
    """
    Answer one question, letting the model call the market functions as often as it needs.

    Args:
        question (str): The user's message
        history (list): Earlier user and assistant messages of the chat
        listings (pd.DataFrame): The scored listings the functions search
        api_key (str): The Groq API key
        model (str): The Groq model id
        max_rounds (int): Most rounds of function calls before giving up
    Returns:
        tuple: The reply text, and the function calls made (name, arguments, result)
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [{"role": "user", "content": question}]
    calls = []
    for _ in range(max_rounds):
        reply = call_llm(messages, api_key, model)
        if not reply.get("tool_calls"):
            return reply.get("content") or "", calls

        # keep the model's request in the conversation, then add one result per call
        messages.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": reply["tool_calls"]})
        for tool_call in reply["tool_calls"]:
            name = tool_call["function"]["name"]
            try:
                arguments = json.loads(tool_call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                arguments = {}
            result = run_tool(name, arguments, listings)
            logger.info(f"Called {name} with {arguments}")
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
    text, calls = answer(sys.argv[1], [], listings, secrets["GROQ_API_KEY"])
    for call in calls:
        print("called", call["name"], call["arguments"])
    print(text)
