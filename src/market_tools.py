import pandas as pd

from src.explain import explain_listing
from src.price_range import predict_range


def filter_listings(df: pd.DataFrame, property_type: str, sale_or_rent: str, place: str = None,
                    bedrooms: int = None, min_size: float = None, max_size: float = None,
                    min_price: float = None, max_price: float = None, in_compound: bool = None) -> pd.DataFrame:
    """
    Select the listings of one segment that match the given filters.

    The place comes from a chat message, so it is matched loosely, ignoring case: listings
    whose district, area or location is exactly that name, or else any that contain it. Price outliers are left out,
    as their prices are implausible for their location.

    Args:
        df (pd.DataFrame): The scored listings
        property_type (str): apartments or villas
        sale_or_rent (str): sale or rent
        place (str): A district, area, compound or neighborhood name, or part of one
        bedrooms (int): Exact number of bedrooms
        min_size, max_size (float): Size range in m²
        min_price, max_price (float): Price range in EGP (rent per month)
        in_compound (bool): Only listings inside (True) or outside (False) compounds and gated cities
    Returns:
        pd.DataFrame: The matching listings
    """
    listings = df[(df["property_type"] == property_type) & (df["sale_or_rent"] == sale_or_rent)
                  & ~df["is_price_outlier"]]
    if place:
        place = place.strip().lower()
        # an exact name wins, so "Maadi" is Maadi, not also Zahraa Al Maadi or Maadi View in Shorouk
        exact = pd.Series(False, index=listings.index)
        partial = pd.Series(False, index=listings.index)
        for column in ["district", "area", "location"]:
            names = listings[column].str.lower()
            exact |= (names == place).fillna(False)
            partial |= names.str.contains(place, regex=False).fillna(False)
        listings = listings[exact] if exact.any() else listings[partial]
    if bedrooms is not None:
        listings = listings[listings["bedrooms"] == bedrooms]
    if min_size is not None:
        listings = listings[listings["area (m²)"] >= min_size]
    if max_size is not None:
        listings = listings[listings["area (m²)"] <= max_size]
    if min_price is not None:
        listings = listings[listings["price"] >= min_price]
    if max_price is not None:
        listings = listings[listings["price"] <= max_price]
    if in_compound is not None:
        listings = listings[listings["is_compound"] == in_compound]
    return listings


def market_stats(df: pd.DataFrame, property_type: str, sale_or_rent: str, place: str = None,
                 bedrooms: int = None, min_size: float = None, max_size: float = None,
                 group_by: str = None, sort_groups_by: str = "listings", in_compound: bool = None) -> dict:
    """
    Summarize asking prices for a segment, optionally broken down by one column.

    Args:
        df (pd.DataFrame): The scored listings
        property_type, sale_or_rent, place, bedrooms, min_size, max_size, in_compound: As in filter_listings
        group_by (str): district, location, bedrooms, property_subtype, finishing or furnished
        sort_groups_by (str): listings (most first), cheapest or most_expensive (by median price per m²)
    Returns:
        dict: Counts and median prices, with up to 10 groups when grouped
    """
    listings = filter_listings(df, property_type, sale_or_rent, place, bedrooms, min_size, max_size,
                               in_compound=in_compound)
    if listings.empty:
        return {"error": "No listings match these filters. Try a broader place name or fewer filters."}
    listings = listings.assign(price_per_m2=listings["price"] / listings["area (m²)"])

    stats = {
        "segment": f"{property_type} for {sale_or_rent}",
        "price_unit": "EGP per month" if sale_or_rent == "rent" else "EGP",
        "listings": len(listings),
        "median_price": round(listings["price"].median()),
        "price_25th_percentile": round(listings["price"].quantile(0.25)),
        "price_75th_percentile": round(listings["price"].quantile(0.75)),
        "median_price_per_m2": round(listings["price_per_m2"].median()),
        "median_size_m2": round(listings["area (m²)"].median()),
        # about 10% everywhere by construction; well above that means many listings here ask too much
        "share_of_listings_priced_above_similar_listings": round(listings["above_range"].mean(), 3),
        "typical_share_above_similar_listings": 0.1,
    }
    if group_by:
        if group_by not in ["district", "location", "bedrooms", "property_subtype", "finishing", "furnished"]:
            return {"error": f"Cannot group by {group_by}."}
        # small groups give unstable medians, so only groups with at least 5 listings are kept
        groups = listings.groupby(group_by).agg(
            listings=("price", "size"),
            median_price=("price", "median"),
            median_price_per_m2=("price_per_m2", "median"),
        )
        groups = groups[groups["listings"] >= 5]
        if sort_groups_by == "cheapest":
            groups = groups.sort_values("median_price_per_m2")
        elif sort_groups_by == "most_expensive":
            groups = groups.sort_values("median_price_per_m2", ascending=False)
        else:
            groups = groups.sort_values("listings", ascending=False)
        groups = groups.head(10)
        groups = groups.round().astype(int).reset_index().astype({group_by: str})
        if group_by == "location":
            # so a ranking of places never passes an open neighborhood off as a compound
            compound_locations = set(listings.loc[listings["is_compound"], "location"])
            groups["type"] = ["compound" if location in compound_locations else "open neighborhood"
                              for location in groups["location"]]
        stats["groups"] = groups.to_dict("records")
    return stats


def search_listings(df: pd.DataFrame, property_type: str, sale_or_rent: str, place: str = None,
                    bedrooms: int = None, min_size: float = None, max_size: float = None,
                    min_price: float = None, max_price: float = None,
                    sort_by: str = "best_value", limit: int = 5, in_compound: bool = None) -> dict:
    """
    Find listings that match the filters.

    "best_value" sorts by how far the asking price is below the price similar listings ask,
    using each listing's out-of-fold prediction, so the model never saw the listing it scores.

    Args:
        df (pd.DataFrame): The scored listings
        property_type, sale_or_rent, place, bedrooms, min_size, max_size, min_price, max_price, in_compound:
            As in filter_listings
        sort_by (str): best_value, cheapest, largest or newest
        limit (int): Number of listings to return, at most 10
    Returns:
        dict: The number of matches and the top listings
    """
    listings = filter_listings(df, property_type, sale_or_rent, place, bedrooms,
                               min_size, max_size, min_price, max_price, in_compound)
    if listings.empty:
        return {"error": "No listings match these filters. Try a broader place name or fewer filters."}

    sort_columns = {
        "best_value": ("price_vs_predicted", True),
        "cheapest": ("price", True),
        "largest": ("area (m²)", False),
        "newest": ("listing_date", False),
    }
    if sort_by not in sort_columns:
        return {"error": f"Cannot sort by {sort_by}."}
    column, ascending = sort_columns[sort_by]
    top = listings.sort_values(column, ascending=ascending).head(min(limit, 10))

    results = []
    for _, listing in top.iterrows():
        results.append({
            "title": listing["title"],
            "location": listing["location"],
            "district": listing["district"],
            "subtype": listing["property_subtype"],
            "in_compound": bool(listing["is_compound"]),
            "size_m2": round(listing["area (m²)"]),
            "bedrooms": None if pd.isna(listing["bedrooms"]) else int(listing["bedrooms"]),
            "price": round(listing["price"]),
            "similar_listings_ask": round(listing["predicted"]),
            "vs_similar_listings_percent": round(listing["price_vs_predicted"], 1),
            "above_similar_listings": bool(listing["above_range"]),
            # far below similar listings is as often a wrong price (a down payment, a bait price) as a bargain
            "below_similar_listings": bool(listing["below_range"]),
            "price_warning": "Far below similar listings: the price may be a down payment or a bait price, "
                             "check before trusting it" if listing["price_vs_predicted"] < -40 else None,
            "listing_date": str(listing["listing_date"].date()) if pd.notna(listing["listing_date"]) else None,
        })
    return {"matches": len(listings), "sorted_by": sort_by, "listings": results}


def summarize_prices(listings: pd.DataFrame) -> dict:
    """
    Median and middle half of the asking prices of some listings, with the median per m².
    """
    return {
        "listings": len(listings),
        "median_price": round(listings["price"].median()),
        "middle_half_of_listings": [round(listings["price"].quantile(0.25)), round(listings["price"].quantile(0.75))],
        "median_price_per_m2": round((listings["price"] / listings["area (m²)"]).median()),
    }


def area_summary(df: pd.DataFrame, property_type: str, sale_or_rent: str, place: str = None,
                 bedrooms: int = None) -> dict:
    """
    A detailed picture of asking prices in an area, as one median hides most of it: 5th
    Settlement rents run from 25K outside compounds to 70K inside them.

    Groups with fewer than 5 listings are left out, as their medians are unstable.

    Args:
        df (pd.DataFrame): The scored listings
        property_type, sale_or_rent, place, bedrooms: As in filter_listings
    Returns:
        dict: The overall range, prices inside and outside compounds, by furnishing (rent) or
        completion status (sale), by bedrooms, the most listed compounds, and notes on the data
    """
    listings = filter_listings(df, property_type, sale_or_rent, place, bedrooms)
    if listings.empty:
        return {"error": "No listings match these filters. Try a broader place name or fewer filters."}

    summary = {
        "segment": f"{property_type} for {sale_or_rent}",
        "place": place or "all of Cairo",
        "price_unit": "EGP per month" if sale_or_rent == "rent" else "EGP",
        "overall": {**summarize_prices(listings),
                    "low_end_10th_percentile": round(listings["price"].quantile(0.1)),
                    "high_end_90th_percentile": round(listings["price"].quantile(0.9)),
                    "median_size_m2": round(listings["area (m²)"].median())},
    }
    # rents split most by furnishing, sales by whether the unit is built yet
    split_columns = {"inside_or_outside_compounds": "is_compound",
                     "by_furnishing" if sale_or_rent == "rent" else "by_completion_status":
                         "furnished" if sale_or_rent == "rent" else "completion status"}
    if bedrooms is None:
        split_columns["by_bedrooms"] = "bedrooms"
    for name, column in split_columns.items():
        groups = {}
        for value, group in listings.groupby(column):
            if len(group) >= 5:
                if column == "is_compound":
                    value = "inside compounds" if value else "outside compounds"
                groups[str(value)] = summarize_prices(group)
        if groups:
            summary[name] = groups

    compounds = listings[listings["is_compound"]]["location"].value_counts()
    compounds = compounds[compounds >= 5].head(5)
    if len(compounds) > 1:
        summary["most_listed_compounds"] = {location: summarize_prices(listings[listings["location"] == location])
                                            for location in compounds.index}

    # the model tends to shorten a summary to one number, so the main points come as sentences it repeats
    unit = " a month" if sale_or_rent == "rent" else ""
    short = lambda price: f"{price / 1e6:.1f}M" if price >= 1e6 else f"{price / 1e3:.0f}K"
    overall = summary["overall"]
    key_points = [f"Median {short(overall['median_price'])}{unit}; half of the {overall['listings']:,} listings ask "
                  f"between {short(overall['middle_half_of_listings'][0])} and {short(overall['middle_half_of_listings'][1])}, "
                  f"from {short(overall['low_end_10th_percentile'])} at the low end to "
                  f"{short(overall['high_end_90th_percentile'])} at the high end"]
    for name in ["inside_or_outside_compounds", "by_furnishing", "by_completion_status", "by_bedrooms"]:
        if name in summary:
            label = {"by_furnishing": "furnished ", "by_bedrooms": "bedrooms "}.get(name, "")
            parts = [f"{label}{value}: {short(group['median_price'])} ({group['listings']:,} listings)"
                     for value, group in summary[name].items()]
            key_points.append(f"{name.replace('_', ' ').capitalize()}: " + "; ".join(parts))
    if "most_listed_compounds" in summary:
        key_points.append("Most listed compounds: " + "; ".join(
            f"{location} {short(group['median_price'])}" for location, group in summary["most_listed_compounds"].items()))

    notes = []
    compound_share = listings["is_compound"].mean()
    if compound_share > 0.7:
        notes.append(f"{compound_share:.0%} of these listings are in compounds or gated cities, so the overall "
                     f"median leans towards compound prices")
    outside = (~listings["is_compound"]).sum()
    if 0 < outside < 30:
        notes.append(f"Only {outside} listings are outside compounds, so their prices are a rough guide")
    summary["key_points"] = key_points + notes
    return summary


def estimate_price(df: pd.DataFrame, price_model: dict, property_type: str, sale_or_rent: str, place: str,
                   size: float = None, bedrooms: int = None, bathrooms: int = None,
                   property_subtype: str = None, finishing: str = None, furnished: str = None,
                   asking_price: float = None) -> dict:
    """
    Estimate what similar listings ask for a described unit and, given an asking price,
    check it against them.

    The place is matched to the location with the most listings among those whose name
    contains it. Details the user didn't give start at what is typical: the size and rooms
    at that location's median, the categories at the segment's typical listing.

    Args:
        df (pd.DataFrame): The scored listings
        price_model (dict): The segment's model, config, price_range and reference
        property_type, sale_or_rent, place: As in filter_listings
        size (float): Size in m²
        bedrooms, bathrooms (int): Room counts
        property_subtype, finishing, furnished (str): Category values the model knows
        asking_price (float): A price to check, in EGP (rent per month)
    Returns:
        dict: The estimate, its range, its main drivers and the check of the asking price
    """
    listings = filter_listings(df, property_type, sale_or_rent, place)
    if listings.empty:
        return {"error": f"No {property_type} for {sale_or_rent} found in '{place}'. Try another spelling."}
    # an exact name wins, otherwise the best covered place that contains the name
    exact = listings[listings["location"].str.lower() == place.strip().lower()]
    location = (exact if not exact.empty else listings)["location"].value_counts().index[0]
    location_df = listings[listings["location"] == location]

    config = price_model["config"]
    reference = price_model["reference"]
    columns = config["models"]
    notes = []
    row = {
        "district": location_df["district"].mode()[0],
        "location": location,
        "area": location_df["area"].mode()[0] if location_df["area"].notna().any() else "unknown",
        "area (m²)": float(size) if size else float(location_df["area (m²)"].median()),
        "bedrooms": bedrooms if bedrooms else int(location_df["bedrooms"].median()),
        "bathrooms": bathrooms if bathrooms else int(location_df["bathrooms"].median()),
        "is_corner": False,
        "has_garden": False,
        "is_urgent": False,
    }
    given = {"property_subtype": property_subtype, "finishing": finishing, "furnished": furnished}
    for column in columns["category_columns"]:
        if column == "district":
            continue
        row[column] = reference[column]
        value = given.get(column)
        if value:
            known = df[column].dropna().unique().tolist()
            if value in known:
                row[column] = value
            else:
                notes.append(f"'{value}' is not a known {column}, used '{reference[column]}'")
    for amenity in columns["amenity_columns"]:
        row[amenity] = bool(reference[amenity])
    row = pd.DataFrame([row])

    estimate = predict_range(price_model["model"], row, price_model["price_range"], config).iloc[0]
    effects = explain_listing(price_model["model"], row, reference, config)
    effects = effects[effects.abs() >= 0.5].head(5)

    result = {
        "segment": f"{property_type} for {sale_or_rent}",
        "price_unit": "EGP per month" if sale_or_rent == "rent" else "EGP",
        "location_used": location,
        "district": row["district"][0],
        "inputs_used": {"size_m2": round(row["area (m²)"][0]), "bedrooms": int(row["bedrooms"][0]),
                        "bathrooms": int(row["bathrooms"][0]),
                        **{column: row[column][0] for column in given if column in row}},
        "similar_listings_ask": round(estimate["predicted"]),
        "range_low": round(estimate["low"]),
        "range_high": round(estimate["high"]),
        "share_of_similar_listings_in_range": price_model["price_range"]["test_coverage"],
        "main_drivers_percent_vs_typical_listing": effects.to_dict(),
        "listings_in_location": len(location_df),
    }
    if notes:
        result["notes"] = notes
    if asking_price:
        difference = round((asking_price / estimate["predicted"] - 1) * 100, 1)
        if asking_price > estimate["high"]:
            verdict = "above similar listings"
        elif asking_price < estimate["low"]:
            verdict = "below similar listings"
        else:
            verdict = "in line with similar listings"
        result["asking_price_check"] = {"asking_price": round(asking_price), "verdict": verdict,
                                        "percent_vs_similar_listings": difference}
    return result
