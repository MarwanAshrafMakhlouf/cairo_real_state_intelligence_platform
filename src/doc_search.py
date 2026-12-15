import os
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def load_doc_sections(paths: list) -> pd.DataFrame:
    """
    Split the project docs into sections, one per heading, so a search returns the part of a
    doc that answers the question rather than the whole file.

    Mermaid diagrams are dropped: their node labels repeat the text around them and only add
    noise to the search.

    Args:
        paths (list): Markdown files to index
    Returns:
        pd.DataFrame: One row per section with doc, section and text
    """
    sections = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        text = re.sub(r"```mermaid.*?```", "", text, flags=re.DOTALL)
        doc = os.path.basename(path)
        # a section runs from one heading to the next; its title keeps the parent heading for context
        parent = ""
        for block in re.split(r"\n(?=#{1,3} )", text):
            lines = block.strip().split("\n")
            heading = lines[0].lstrip("#").strip()
            body = "\n".join(lines[1:]).strip()
            if block.startswith("## ") or block.startswith("# "):
                parent = heading
                title = heading
            else:
                title = f"{parent} > {heading}"
            if len(body.split()) >= 15:
                sections.append({"doc": doc, "section": title, "text": body})
    return pd.DataFrame(sections)


def build_doc_index(paths: list) -> dict:
    """
    Index the doc sections for search with TF-IDF over words and word pairs. The docs are a
    few thousand words, so this is as good as embeddings here and needs no model download.

    Args:
        paths (list): Markdown files to index
    Returns:
        dict: The sections, the fitted vectorizer and the section vectors
    """
    sections = load_doc_sections(paths)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    # the title is indexed with the text, as it often names the topic the text never repeats
    vectors = vectorizer.fit_transform(sections["doc"].str.replace(".md", "", regex=False).str.replace("_", " ")
                                       + " " + sections["section"] + " " + sections["text"])
    return {"sections": sections, "vectorizer": vectorizer, "vectors": vectors}


def search_docs(index: dict, query: str, top_k: int = 3) -> dict:
    """
    Find the doc sections that best match a question.

    Args:
        index (dict): The index from build_doc_index
        query (str): The question, in English
        top_k (int): Number of sections to return
    Returns:
        dict: The best sections, each with its doc, section title and text
    """
    scores = linear_kernel(index["vectorizer"].transform([query]), index["vectors"]).ravel()
    best = scores.argsort()[::-1][:top_k]
    results = []
    for position in best:
        if scores[position] == 0:
            break
        section = index["sections"].iloc[position]
        # long sections are cut so three of them stay within the model's rate limit
        results.append({"doc": section["doc"], "section": section["section"], "text": section["text"][:2000]})
    if not results:
        return {"error": "Nothing in the docs matches. Try other words, in English."}
    return {"sections": results}
