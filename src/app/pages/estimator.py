import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.app.data_loader import load_price_model, load_scored_listings
from src.explain import explain_listing
from src.price_range import predict_district_range, predict_range


def category_options(df: pd.DataFrame, column: str) -> list:
    """
    The values of a category the model was trained on, most common first. A missing value
    was trained as "unknown", so it stays a choice.
    """
    return df[column].astype(object).fillna("unknown").value_counts().index.tolist()


def format_price(price: float, transaction: str, unit: bool = True) -> str:
    """
    Sale prices in millions, rents in thousands a month. unit=False drops the currency, for
    the first number of a range.
    """
    if transaction == "Rent":
        text = f"{price / 1000:,.1f}K"
        return f"{text} EGP / month" if unit else text
    text = f"{price / 1000000:,.2f}M"
    return f"{text} EGP" if unit else text


st.subheader("Price Estimator")
st.markdown("See what similar listings ask for a property in Cairo, or check whether a price you were "
            "offered is in line with them. The estimates come from models trained on about 71,000 listings "
            "from a public Egyptian property listings website, one for each of apartments and villas, "
            "for sale and for rent.")
with st.expander("How it works"):
    st.markdown(
        "- **What you get:** the price similar listings ask, and the range where about 8 in 10 of them are priced.\n"
        "- **How accurate:** half of the estimates are within 10% (apartments for sale) to 14% (villas for rent) "
        "of the listing's asking price.\n"
        "- **Asking prices:** the data holds what sellers ask, not what buyers paid, so a price \"above similar "
        "listings\" is high compared with other listings, not proof of a bad deal.\n"
        "- **What it can't see:** the view from a specific unit, its condition, or the building within a compound."
    )

# the page waits for the user to pick what they want before predicting anything
modes = {
    "estimate": ("Estimate a price", "You are selling or renting out a unit and want to know what to ask."),
    "check": ("Check a price", "You saw a listing or got an offer and want to know if the price is fair."),
}
mode_columns = st.columns(2)
for (mode, (label, description)), column in zip(modes.items(), mode_columns):
    with column:
        st.markdown(f"**{label}**")
        st.markdown(description)
        # set in a callback, before the page runs, so the details entered stay when switching modes
        st.button(label, key=f"mode_{mode}", use_container_width=True,
                  type="primary" if st.session_state.get("estimator_mode") == mode else "secondary",
                  on_click=lambda mode=mode: st.session_state.update(estimator_mode=mode))

mode = st.session_state.get("estimator_mode")
if mode is None:
    st.stop()

st.divider()
with st.spinner("Loading listings..."):
    listings = load_scored_listings()

col_filter, col_main = st.columns([1, 3])
with col_filter:
    st.markdown("### The property")

    st.markdown("**Property type**")
    property_types = {"Apartment": "apartments", "Villa": "villas"}
    selected_type = st.radio("Property type", list(property_types.keys()),
                             horizontal=True, label_visibility="collapsed")
    st.markdown("**Transaction**")
    selected_transaction = st.radio("Transaction", ["Sale", "Rent"],
                                    horizontal=True, label_visibility="collapsed")

    segment = f"{property_types[selected_type]}_{selected_transaction.lower()}"
    segment_df = listings[(listings["property_type"] == property_types[selected_type])
                          & (listings["sale_or_rent"] == selected_transaction.lower())]

    with st.spinner("Loading price model..."):
        price_model = load_price_model(segment)
    config = price_model["config"]
    reference = price_model["reference"]
    columns = config["models"]

    # locations come from the listings, so only places the model has seen can be chosen
    st.markdown("**Location**")
    selected_district = st.selectbox("District", segment_df["district"].value_counts().index.tolist())
    district_df = segment_df[segment_df["district"] == selected_district]
    # the whole district is the default, for listings that only give it or a district-wide check
    all_district = f"All of {selected_district}"
    selected_location = st.selectbox("Compound or neighborhood (optional)",
                                     [all_district] + district_df["location"].value_counts().index.tolist())
    whole_district = selected_location == all_district
    location_df = district_df if whole_district else district_df[district_df["location"] == selected_location]
    place_name = selected_district if whole_district else selected_location
    area_values = location_df["area"].dropna()
    selected_area = area_values.mode()[0] if not area_values.empty else "unknown"

    # start from what is typical in the chosen location
    st.markdown("**Unit**")
    size = st.number_input("Size (m²)", min_value=20, max_value=2000, step=5,
                           value=int(location_df["area (m²)"].median()))
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10,
                               value=int(location_df["bedrooms"].median()))
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10,
                                value=int(location_df["bathrooms"].median()))

    asking_price = 0
    if mode == "check":
        st.markdown("**Price to check**")
        asking_price = st.number_input("Asking price (EGP)", min_value=0,
                                       step=1000 if selected_transaction == "Rent" else 100000,
                                       help="Rent is per month.")

    # the two most important details are always shown, the rest start at the typical listing
    categories = {}
    for column in ["property_subtype", "finishing"]:
        options = category_options(segment_df, column)
        categories[column] = st.selectbox(column.replace("_", " ").capitalize(), options)

    with st.expander("More details"):
        for column in columns["category_columns"]:
            if column in ["district", "property_subtype", "finishing"]:
                continue
            options = category_options(segment_df, column)
            label = "Floor" if column == "level_clean" else column.capitalize()
            categories[column] = st.selectbox(label, options, index=options.index(reference[column]))
        is_corner = st.checkbox("Corner unit")
        has_garden = st.checkbox("Garden")
        amenities = st.multiselect("Amenities", columns["amenity_columns"],
                                   default=[a for a in columns["amenity_columns"] if reference[a] == 1])

    row = {
        "district": selected_district,
        "location": selected_location,
        "area": selected_area,
        "area (m²)": float(size),
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "is_corner": is_corner,
        "has_garden": has_garden,
        # an owner pricing their unit is not an urgent sale
        "is_urgent": False,
    }
    row.update(categories)
    for amenity in columns["amenity_columns"]:
        row[amenity] = amenity in amenities

    # nothing is predicted until the user asks; the inputs are kept so later edits can be noticed
    inputs = {"mode": mode, "segment": segment, "row": row, "asking_price": asking_price}
    if st.button(modes[mode][0], type="primary", use_container_width=True):
        if mode == "check" and asking_price == 0:
            st.warning("Enter the price you want to check.")
        else:
            st.session_state["estimator_inputs"] = inputs

with col_main:
    submitted = st.session_state.get("estimator_inputs")
    if submitted is None or submitted["mode"] != mode:
        st.info(f"Describe the property on the left, then press **{modes[mode][0]}**.")
        st.stop()
    if submitted != inputs:
        st.info(f"You changed the details. Press **{modes[mode][0]}** again to update the result.")
        st.stop()

    if whole_district:
        # the same unit in every location of the district, weighted by how much each is listed
        counts = district_df[~district_df["is_price_outlier"]]["location"].value_counts()
        location_areas = district_df.groupby("location")["area"].agg(
            lambda areas: areas.mode()[0] if areas.notna().any() else "unknown")
        rows = pd.DataFrame([{**row, "location": location, "area": location_areas[location]}
                             for location in counts.index])
        estimate = predict_district_range(price_model["model"], rows, counts.to_numpy(dtype=float),
                                          price_model["price_range"], config)
        by_location = estimate["by_location"][counts.to_numpy() >= 10]
        # the drivers are explained on the most listed place; location itself is averaged out
        row = rows.iloc[[0]].reset_index(drop=True)
    else:
        row = pd.DataFrame([row])
        estimate = predict_range(price_model["model"], row, price_model["price_range"], config).iloc[0]
    coverage = price_model["price_range"]["test_coverage"]

    # the check leads with its verdict: the range is where 8 in 10 similar listings sit, so a price
    # above it is high for what the listing offers. Prices are asking prices, hence "listings"
    if mode == "check":
        difference = (asking_price / estimate["predicted"] - 1) * 100
        asking_text = format_price(asking_price, selected_transaction)
        if asking_price > estimate["high"]:
            st.warning(f"**{asking_text} is above similar listings.** It is {difference:.0f}% over what they ask "
                       f"and above the range where {coverage:.0%} of them are priced.")
        elif asking_price < estimate["low"]:
            st.info(f"**{asking_text} is below similar listings.** It is {abs(difference):.0f}% under what they ask. "
                    f"Check that the details are right; it may be a good deal or a wrong price.")
        else:
            st.success(f"**{asking_text} is in line with similar listings**, "
                       f"{abs(difference):.0f}% {'over' if difference > 0 else 'under'} what they ask.")

    col, col1, col2, col3 = st.columns(4)
    with col:
        st.markdown("**Similar listings ask**")
        st.markdown(f"### {format_price(estimate['predicted'], selected_transaction)}")
        st.markdown(f"**{selected_type}, {size:,} m²**")
    with col1:
        st.markdown("**Typical range**")
        st.markdown(f"### {format_price(estimate['low'], selected_transaction, unit=False)} - "
                    f"{format_price(estimate['high'], selected_transaction)}")
        st.markdown(f"**Where {coverage:.0%} of similar listings are priced**")
    with col2:
        if mode == "check":
            st.markdown("**Price checked**")
            st.markdown(f"### {format_price(asking_price, selected_transaction)}")
            st.markdown(f"**{asking_price / size:,.0f} EGP per m²**")
        else:
            st.markdown("**Price per m²**")
            st.markdown(f"### {estimate['predicted'] / size:,.0f} EGP")
            st.markdown(f"**For {selected_transaction.lower()}**")
    with col3:
        st.markdown(f"**Listings in {place_name}**")
        st.markdown(f"### {len(location_df):,}")
        st.markdown(f"**For {selected_transaction.lower()}**")

    st.divider()
    hist_chart, drivers_chart = st.columns(2)

    with hist_chart:
        # compare with units of a similar size where there are enough of them
        similar_df = location_df[~location_df["is_price_outlier"]]
        similar_size = similar_df[similar_df["area (m²)"].between(size * 0.7, size * 1.3)]
        if len(similar_size) >= 10:
            similar_df = similar_size
            similar_label = f"{place_name}, {int(size * 0.7)}-{int(size * 1.3)} m²"
        else:
            similar_label = place_name

        if similar_df.empty:
            st.info(f"No other listings in {place_name} to compare with.")
        else:
            similar_df = similar_df.assign(price_per_m2=similar_df["price"] / similar_df["area (m²)"])
            fig = px.histogram(similar_df, x="price_per_m2", nbins=30,
                               title="Asking price per m² of similar listings",
                               labels={"price_per_m2": "Price per m² (EGP)"})
            fig.add_vrect(x0=estimate["low"] / size, x1=estimate["high"] / size,
                          fillcolor="green", opacity=0.15, line_width=0,
                          annotation_text="typical range", annotation_position="top left")
            fig.add_vline(x=estimate["predicted"] / size, line_dash="dash", line_color="green",
                          annotation_text="estimate")
            if mode == "check":
                fig.add_vline(x=asking_price / size, line_color="firebrick", annotation_text="price checked",
                              annotation_position="bottom right")
            fig.update_layout(yaxis_title="Listings", title_subtitle_text=f"{len(similar_df):,} listings in {similar_label}")
            st.plotly_chart(fig, use_container_width=True)

    with drivers_chart:
        effects = explain_listing(price_model["model"], row, reference, config)
        if whole_district:
            effects = effects.drop(["location", "area"])
        # effects under half a percent would show as 0%
        effects = effects[effects.abs() >= 0.5].head(8)
        labels = {"area (m²)": "Size", "area": "Area", "level_clean": "Floor", "property_subtype": "Subtype",
                  "is_corner": "Corner unit", "has_garden": "Garden"}
        drivers = pd.DataFrame({
            "input": [labels.get(column, column.capitalize()) for column in effects.index],
            "effect": effects.values,
        })
        drivers["direction"] = np.where(drivers["effect"] > 0, "raises the price", "lowers the price")
        fig = px.bar(drivers, x="effect", y="input", orientation="h", color="direction",
                     color_discrete_map={"raises the price": "green", "lowers the price": "firebrick"},
                     title="What drives this estimate",
                     labels={"effect": "Effect on price per m² (%)", "input": ""})
        subtitle = f"Compared with a typical {selected_type.lower()} for {selected_transaction.lower()}"
        if whole_district:
            subtitle += f", location averaged over {selected_district}"
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, title_subtitle_text=subtitle)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Key Insights")
    insights = [
        f"Similar listings ask about **{format_price(estimate['predicted'], selected_transaction)}**, "
        f"and {coverage:.0%} of them are priced between {format_price(estimate['low'], selected_transaction)} "
        f"and {format_price(estimate['high'], selected_transaction)}."
    ]
    if not similar_df.empty:
        median_per_m2 = similar_df["price_per_m2"].median()
        difference = (estimate["predicted"] / size / median_per_m2 - 1) * 100
        if abs(difference) < 1:
            comparison = "**in line with**"
        else:
            comparison = f"**{abs(difference):.0f}% {'above' if difference > 0 else 'below'}**"
        insights.append(f"Per m², the estimate is {comparison} the median asking price "
                        f"of {len(similar_df):,} listings in {similar_label}.")
    if whole_district and len(by_location) > 1:
        insights.append(f"Across {selected_district}, the same unit ranges from about "
                        f"**{format_price(by_location.min(), selected_transaction)}** in {by_location.idxmin()} "
                        f"to **{format_price(by_location.max(), selected_transaction)}** in {by_location.idxmax()}. "
                        f"Choose a compound or neighborhood for a closer estimate.")
    raises = drivers[drivers["effect"] > 0]
    lowers = drivers[drivers["effect"] < 0]
    if not raises.empty:
        top = raises.sort_values("effect", ascending=False).iloc[0]
        insights.append(f"**{top['input']}** adds the most: +{top['effect']:.0f}% per m² compared with a typical listing.")
    if not lowers.empty:
        top = lowers.sort_values("effect").iloc[0]
        insights.append(f"**{top['input']}** takes away the most: {top['effect']:.0f}% per m².")
    # every listing was scored by a model that never saw it, so this share is a fair one
    above_share = location_df["above_range"].mean()
    insights.append(f"In {place_name}, **{above_share:.0%}** of listed {selected_type.lower()}s "
                    f"are priced above similar listings, against "
                    f"{segment_df['above_range'].mean():.0%} across all {selected_type.lower()}s for {selected_transaction.lower()}.")
    insights.append("Prices on the site are asking prices, so the estimate is what similar listings ask, "
                    "not what they sell for.")
    for insight in insights:
        st.markdown(f"- {insight}")
