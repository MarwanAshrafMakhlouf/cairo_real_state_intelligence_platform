# Cairo Real Estate Intelligence Platform

> **Status:** In Development | **Last Updated:** December 2026

An end-to-end data science application that brings transparency to Cairo's residential real estate market through web scraping, exploratory analysis, interactive visualizations and, in progress, machine learning price estimation and an overprice detector.

[![Streamlit App it's live now](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cairorealstateintellplatform.streamlit.app/)
![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

---

## Table of Contents

- [Overview](#overview)
- [App Pages](#app-pages)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Data Pipeline](#data-pipeline)
- [Key Insights](#key-insights)
- [Tech Stack](#tech-stack)
- [Development Roadmap](#development-roadmap)
- [Limitations](#limitations)
- [Documentation](#documentation)
- [License](#license)
- [Contact](#contact)

---

## Overview

The Cairo Real Estate Intelligence Platform addresses the opacity and inconsistency in Egypt's residential property market. This platform provides:

- **Market transparency** through district-level price benchmarking
- **Interactive exploration** of 75k Cairo property listings
- **Data-driven insights** into pricing patterns and market dynamics
- **Valuation support** (in progress) through ML price estimates and an overprice check

**This is a portfolio project demonstrating end-to-end data science capabilities from data collection to deployment.**

### Problem Statement

Cairo's real estate market suffers from:
- Inconsistent pricing with similar properties varying wildly
- Information asymmetry where buyers lack objective valuation tools
- Mixed Arabic/English data with inconsistent spelling and formatting
- No centralized platform for market analysis

### Solution

A data-driven platform that collects real-world listings, normalizes messy Arabic text, analyzes structural pricing patterns, and serves the results through an interactive dashboard.

---

## App Pages

**[Try the app live](https://cairorealstateintellplatform.streamlit.app/)**

### Market Overview
Headline numbers for the selected segment (listings, median price, most active district) and price distributions, filtered by property type, sale or rent, and location.

### Market Explorer
Ten market questions, each answered with a chart and key insights: best value locations, size vs price per m², furnishing, property subtype, demand velocity, luxury concentration, amenities, mean vs median gap, bedroom count, and off-plan vs ready.

### Price Estimator (coming soon)
Price predictions from one model per market segment, with an overprice check that flags listings priced above similar listings.

### Market Chatbot (coming soon)
An assistant that answers market questions by calling functions over the data and the price models.

---

## Installation

### Prerequisites
- Python 3.9
- [uv](https://github.com/astral-sh/uv) package manager

### Quick Start

**1. Clone the repository**
```bash
git clone https://github.com/MarwanAshrafMakhlouf/cairo_real_state_intelligence_platform.git
cd cairo_real_state_intelligence_platform
```

**2. Install dependencies**
```bash
uv sync
```

**3. Run the application** (from the repository root)
```bash
uv run streamlit run main.py
```

The app will open in your browser at `http://localhost:8501`.

The app downloads the cleaned dataset from Hugging Face, so it needs a `.streamlit/secrets.toml` with the Hugging Face settings. The scraping and cleaning steps also need a `config.yaml`. Neither file is in the repository. See the [docs](#documentation) for how each step runs.

---

## Project Structure

```
cairo_real_state_intelligence_platform/
├── main.py                  # Streamlit entry point, registers the pages
├── src/
│   ├── scrape_links.py      # Collects listing links from search pages
│   ├── scraper.py           # Scrapes each listing page
│   ├── cleaning.py          # Raw CSV -> cleaned parquet
│   ├── features.py          # Builds the modeling tables per segment
│   ├── utils.py             # Logger
│   └── app/
│       ├── data_loader.py   # Downloads data from Hugging Face
│       ├── filters.py       # Shared page filters
│       ├── components/      # Reusable UI components
│       ├── pages/           # Home, Overview, Explorer, Estimator, Chatbot
│       └── questions/       # One module per Explorer question (Q1-Q10)
├── notebooks/               # Record of scraping, cleaning, EDA and feature work
│   ├── scraper.ipynb
│   ├── data_cleaner.ipynb
│   ├── EDA.ipynb
│   └── feature_engineering.ipynb
├── docs/                    # Detailed documentation
├── pyproject.toml           # Dependencies (managed with uv)
└── README.md
```

---

## Data Pipeline

```
 dubizzle.com.eg
       |
       v
 scrape_links.py ----> listing links (CSV)
       |
       v
 scraper.py      ----> raw listings (CSV)
       |
       v
 cleaning.py     ----> cleaned dataset (parquet)
       |
       +------------------------+
       v                        v
 EDA notebook             features.py
 (price tiers)            (one table per segment)
       |                        |
       v                        v
 Hugging Face  ---------> Streamlit app        price models (in progress)
```

1. **Link collection** - search pages for every property type and location are walked to collect listing links
2. **Scraping** - each listing page is fetched and parsed into structured fields
3. **Cleaning** - Arabic/English text handling, type fixes, imputation of floor level, finishing and rental frequency
4. **Feature engineering** - one modeling table per segment, with a grouped train/test split
5. **App** - the cleaned data is uploaded to Hugging Face, where the Streamlit app reads it

### Data Sources
- **Data is collected from publicly accessible real estate listing websites. All data scraped is publicly visible without authentication.**
- **Collection Period:** 2024-04-29 to 2026-05-04
- **Total Listings:** 76k+ scraped, 75k after cleaning, across 40 districts
- **Geographic Coverage:** Cairo metropolitan area

### Data Quality
- **Collection Success Rate:** 99.97%
- **Data Retention After Cleaning:** 97.73%
- **Districts Covered:** 40 Districts
- **Duplicate Rate:** 2.2%

The listings mix Arabic and English, often in the same title, so every extraction step handles both languages. The full cleaning decisions are in [data_cleaning.md](docs/data_cleaning.md).

---

## Key Insights

- Location drives price more than size. Madinaty has the highest sale price per m² and Obour City the lowest, a 2.75x spread.
- Furnished rentals cost 83% more per m² than unfurnished ones.
- Mid-size properties (101-200 m²) are the best value per m²; the smallest and largest units cost the most.
- Off-plan units list slightly below ready ones overall, but carry a premium in growth districts like Mostakbal City.

All findings, with numbers, are in [EDA.md](docs/EDA.md#market-insights). For interactive analysis, use the [Market Explorer](https://cairorealstateintellplatform.streamlit.app/explorer).

---

## Tech Stack

- **Python 3.9** - Primary programming language
- **Pandas & NumPy** - Data manipulation
- **Streamlit** - Interactive web application framework
- **Plotly, Matplotlib & Seaborn** - Visualizations
- **Scikit-learn** - Modeling (in progress)
- **curl_cffi & Selenium** - Web scraping with anti-detection handling
- **Hugging Face Hub** - Data hosting for the app
- **uv** - Python package management
- **Jupyter** - Interactive analysis

---

## Development Roadmap

### Done
- [x] Data collection from Cairo real estate platforms
- [x] Bilingual (Arabic/English) data cleaning pipeline
- [x] Exploratory market analysis
- [x] Interactive Streamlit dashboard (Overview and Explorer)
- [x] Deployment on Streamlit Cloud
- [x] Feature engineering

### In Progress
- [ ] Price models, one per segment, with SHAP explanations
- [ ] Overprice detector
- [ ] Price Estimator page
- [ ] Market Chatbot

### Future
- [ ] **Time Series Forecasting** - Predict district-level price trends
- [ ] **Geospatial Analysis** - Distance to amenities and transport

---

## Limitations

### Data Limitations
- **Temporal:** Most listings date from Q2 2026, so the data shows a snapshot of the market, not a trend.
- **Asking prices:** Prices are what sellers ask, not what buyers paid.
- **Coverage:** Limited to listings on public platforms, excludes private deals
- **Self-reported:** Assumes listing information is accurate, not independently verified
- **Survivorship Bias:** The majority of the data is active listings
- **Missing data:** Several columns (finishing level, floor level, rental frequency) required
  imputation, see [data_cleaning.md](docs/data_cleaning.md) for full methodology
- **New Cairo Bias:** The dataset is heavily concentrated in New Cairo, so results may be weaker
  in districts with fewer listings

### Technical Limitations
- **Real-time Data:** Manual scraping required for updates (no live API integration)
- **Language:** Interface in English only

**Important Disclaimer:** This tool provides informational estimates only, not financial advice. Always consult licensed real estate professionals and conduct physical property inspections before making decisions.

---

## Documentation

- **[scraper.md](docs/scraper.md)** - How listing pages are scraped
- **[data_cleaning.md](docs/data_cleaning.md)** - Cleaning decisions, imputation methodology, and findings
- **[EDA.md](docs/EDA.md)** - Exploratory analysis and market insights
- **[feature_engineering.md](docs/feature_engineering.md)** - Modeling tables, grouped train/test split and title features
- **[price_models.md](docs/price_models.md)** - The four price models, how they were chosen, and their results
- **[overprice_detector.md](docs/overprice_detector.md)** - How listings are checked against similar listings

---

## License

This project is licensed under the MIT License, see the [LICENSE](LICENSE) file for details.

### Data Usage
Property listing data was collected from public sources for educational and non-commercial purposes only. This project respects website terms of service and implements rate-limiting to avoid server strain. Data is not redistributed.

---

## Contact

**Marwan Ashraf**
- **GitHub:** [@MarwanAshrafMakhlouf](https://github.com/MarwanAshrafMakhlouf)
- **LinkedIn:** [Linkedin Profile](https://www.linkedin.com/in/marwan-ashraf-9846a1202/)
- **Email:** marwanashrafmakhlouf@gmail.com
- **Portfolio:** [Portfolio](https://marwanashrafmakhlouf.github.io/Portfolio/)
- **Blog:** [Medium](https://medium.com/@marwanashraf593)

---

## Learning Outcomes

This project demonstrates:
- **Data Engineering** - Web scraping, ETL pipelines, bilingual Arabic/English text normalization
- **Data Science** - EDA, feature engineering, ML modeling, validation
- **Data Visualization** - Interactive dashboards, storytelling with data
- **Software Engineering** - Code organization, logging, documentation
- **Domain Expertise** - Real estate market analysis, Cairo pricing dynamics

---

**If you find this project useful or interesting, please consider starring it on GitHub!**
