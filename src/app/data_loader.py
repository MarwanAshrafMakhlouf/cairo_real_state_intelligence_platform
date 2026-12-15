import glob
import json

import joblib
import streamlit as st 
import pandas as pd
from huggingface_hub import hf_hub_download
import yaml

from src.doc_search import build_doc_index

@st.cache_data
def load_data():
    file_path = hf_hub_download(
        repo_id = st.secrets["HF_REPO"],
        filename = st.secrets["HF_FILENAME"],
        repo_type = st.secrets["HF_REPO_TYPE"],
        token = st.secrets["HF_TOKEN"]
    )
    return pd.read_parquet(file_path)

@st.cache_data
def location_loader():
    file_path = hf_hub_download(
        repo_id = st.secrets["HF_REPO"],
        filename = st.secrets["HF_LOCATIONS_FILENAME"],
        repo_type = st.secrets["HF_REPO_TYPE"],
        token = st.secrets["HF_TOKEN"]
    )
    with open(file_path, 'r') as f:
        location_data = yaml.safe_load(f)
    locations ={ }
    for district in location_data:
        d_name = district['district']
        locations[d_name] = {}
        for area in district.get("areas", []):
            a_name = area['name']
            locations[d_name][a_name] = [n["name"] for n in area.get("neighborhoods", [])]
    return locations

@st.cache_resource
def load_price_model(segment: str) -> dict:
    """
    Download one segment's price model with its range and reference listing.

    The model bundle carries the column lists it was trained on, so the app rebuilds the
    feature settings from it and does not need config.yaml.

    Args:
        segment (str): The segment name, e.g. apartments_sale
    Returns:
        dict: model, config (feature settings), price_range and reference
    """
    files = {}
    for name in [f"{segment}.joblib", f"{segment}_range.json", f"{segment}_reference.json"]:
        files[name] = hf_hub_download(
            repo_id = st.secrets["HF_REPO"],
            filename = f"models/{name}",
            repo_type = st.secrets["HF_REPO_TYPE"],
            token = st.secrets["HF_TOKEN"]
        )
    bundle = joblib.load(files[f"{segment}.joblib"])
    columns = bundle["columns"]
    config = {
        "models": columns,
        "data_source": {"real_estate_website": {"features_list": columns["amenity_columns"]}},
    }
    with open(files[f"{segment}_range.json"], encoding="utf-8") as f:
        price_range = json.load(f)
    with open(files[f"{segment}_reference.json"], encoding="utf-8") as f:
        reference = json.load(f)
    return {"model": bundle["model"], "config": config, "price_range": price_range, "reference": reference}


@st.cache_data
def load_scored_listings():
    file_path = hf_hub_download(
        repo_id = st.secrets["HF_REPO"],
        filename = "models/scored_listings.parquet",
        repo_type = st.secrets["HF_REPO_TYPE"],
        token = st.secrets["HF_TOKEN"]
    )
    return pd.read_parquet(file_path)


@st.cache_resource
def load_doc_index() -> dict:
    # the docs ship with the app's code, so they are read locally, not from Hugging Face
    return build_doc_index(sorted(glob.glob("docs/*.md")) + ["README.md"])
