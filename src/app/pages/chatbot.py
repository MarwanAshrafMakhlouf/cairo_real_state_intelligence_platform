import requests
import streamlit as st

from src.app.data_loader import load_doc_index, load_price_model, load_scored_listings
from src.chatbot import answer

st.subheader("Market Chatbot")
st.markdown("Ask about prices, compounds and listings, get an estimate for a unit, "
            "or ask how the data and models work. Arabic or English.")

if "GROQ_API_KEY" not in st.secrets:
    st.warning("The chatbot needs a GROQ_API_KEY in the app's secrets.")
    st.stop()

with st.spinner("Loading listings and price models..."):
    listings = load_scored_listings()
    price_models = {segment: load_price_model(segment)
                    for segment in ["apartments_sale", "villas_sale", "apartments_rent", "villas_rent"]}
    doc_index = load_doc_index()

if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []
messages = st.session_state["chat_messages"]

# starting points, shown only before the first question
examples = [
    "What is the median price of a 3 bedroom apartment for sale in Madinaty?",
    "Which compounds in New Cairo have the cheapest apartments per m²?",
    "Is 9M EGP fair for a 150 m² finished apartment in Madinaty?",
    "كم متوسط إيجار الشقق في التجمع الخامس؟",
    "How does the overprice check work?",
]
question = st.chat_input("Ask about the Cairo market...")
if not messages and not question:
    st.markdown("**Try asking:**")
    for example in examples:
        if st.button(example, key=example):
            question = example

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Looking at the listings..."):
            try:
                # the last few turns are enough context and keep each request within the free rate limit
                history = [{"role": m["role"], "content": m["content"]} for m in messages[-6:]]
                reply, calls = answer(question, history, listings, price_models, doc_index,
                                      st.secrets["GROQ_API_KEY"])
            except requests.RequestException:
                reply, calls = ("The language model service is busy or unreachable right now. "
                                "Please try again in a minute."), []
        st.markdown(reply)
        # show where the numbers came from, so an answer can be checked
        if calls:
            with st.expander("Data used for this answer"):
                for call in calls:
                    given = {name: value for name, value in call["arguments"].items() if value is not None}
                    st.markdown(f"**{call['name']}** with `{given}`")
                    st.json(call["result"], expanded=False)
    messages.append({"role": "user", "content": question})
    messages.append({"role": "assistant", "content": reply})

if messages and st.button("Clear chat"):
    st.session_state["chat_messages"] = []
    st.rerun()

st.caption("Prices are asking prices from listings scraped in 2026, not sale prices. "
           "Answers come from an open model on Groq and can be wrong; check the data used.")
