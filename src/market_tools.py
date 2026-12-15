import pandas as pd


def filter_listings(df: pd.DataFrame, property_type: str, sale_or_rent: str, place: str = None,
                    bedrooms: int = None, min_size: float = None, max_size: float = None,
                    min_price: float = None, max_price: float = None) -> pd.DataFrame:
    """
    Select the listings of one segment that match the given filters.

    The place comes from a chat message, so it is matched loosely: any listing whose
    district, area or location contains it, ignoring case. Price outliers are left out,
    as their prices are implausible for their location.

    Args:
        df (pd.DataFrame): The scored listings
        property_type (str): apartments or villas
        sale_or_rent (str): sale or rent
        place (str): A district, area, compound or neighborhood name, or part of one
        bedrooms (int): Exact number of bedrooms
        min_size, max_size (float): Size range in m²
        min_price, max_price (float): Price range in EGP (rent per month)
    Returns:
        pd.DataFrame: The matching listings
    """
    listings = df[(df["property_type"] == property_type) & (df["sale_or_rent"] == sale_or_rent)
                  & ~df["is_price_outlier"]]
    if place:
        place = place.strip().lower()
        matches = pd.Series(False, index=listings.index)
        for column in ["district", "area", "location"]:
            matches |= listings[column].str.lower().str.contains(place, regex=False).fillna(False)
        listings = listings[matches]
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
    return listings


def market_stats(df: pd.DataFrame, property_type: str, sale_or_rent: str, place: str = None,
                 bedrooms: int = None, min_size: float = None, max_size: float = None,
                 group_by: str = None, sort_groups_by: str = "listings") -> dict:
    """
    Summarize asking prices for a segment, optionally broken down by one column.

    Args:
        df (pd.DataFrame): The scored listings
        property_type, sale_or_rent, place, bedrooms, min_size, max_size: As in filter_listings
        group_by (str): district, location, bedrooms, property_subtype, finishing or furnished
        sort_groups_by (str): listings (most first), cheapest or most_expensive (by median price per m²)
    Returns:
        dict: Counts and median prices, with up to 10 groups when grouped
    """
    listings = filter_listings(df, property_type, sale_or_rent, place, bedrooms, min_size, max_size)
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
        stats["groups"] = groups.round().astype(int).reset_index().astype({group_by: str}).to_dict("records")
    return stats


def search_listings(df: pd.DataFrame, property_type: str, sale_or_rent: str, place: str = None,
                    bedrooms: int = None, min_size: float = None, max_size: float = None,
                    min_price: float = None, max_price: float = None,
                    sort_by: str = "best_value", limit: int = 5) -> dict:
    """
    Find listings that match the filters.

    "best_value" sorts by how far the asking price is below the price similar listings ask,
    using each listing's out-of-fold prediction, so the model never saw the listing it scores.

    Args:
        df (pd.DataFrame): The scored listings
        property_type, sale_or_rent, place, bedrooms, min_size, max_size, min_price, max_price:
            As in filter_listings
        sort_by (str): best_value, cheapest, largest or newest
        limit (int): Number of listings to return, at most 10
    Returns:
        dict: The number of matches and the top listings
    """
    listings = filter_listings(df, property_type, sale_or_rent, place, bedrooms,
                               min_size, max_size, min_price, max_price)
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
