"""Streamlit dashboard. Run with: streamlit run app.py"""
import matplotlib

matplotlib.use("Agg")  # draw charts without a desktop window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from model import (NUTRIENTS, TREE_SETTINGS, clean_data, find_data_file,
                   load_raw_data, train_model)

st.set_page_config(page_title="Starbucks Nutrition Analysis", page_icon="☕", layout="wide")
sns.set_theme(style="whitegrid")
GREEN, BROWN = "#00704A", "#8C6A4F"


@st.cache_data
def get_data(file_stamp):
    """file_stamp changes when the CSV changes, which refreshes the cache."""
    raw = load_raw_data()
    data, notes = clean_data(raw)
    return raw, data, notes


@st.cache_resource
def get_model(data):
    return train_model(data)


def show_value(value, unit):
    return "Not listed" if pd.isna(value) else f"{value:g} {unit}"


def choose_drink(data, key):
    """Three linked dropdowns. Returns the selected row."""
    col1, col2, col3 = st.columns(3)
    category = col1.selectbox("Category", sorted(data["category"].unique()), key=f"{key}_cat")
    in_category = data[data["category"] == category]
    beverage = col2.selectbox("Beverage", sorted(in_category["beverage"].unique()), key=f"{key}_bev")
    options = in_category[in_category["beverage"] == beverage]
    prep = col3.selectbox("Size or preparation", list(options["prep"].unique()), key=f"{key}_prep")
    return options[options["prep"] == prep].iloc[0]


def bar_chart(table, x, y, title, x_label, hue=None):
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.45 * table[y].nunique() + 1)))
    if hue:
        sns.barplot(data=table, x=x, y=y, hue=hue, palette=[GREEN, BROWN], ax=ax)
        ax.legend(title="")
    else:
        sns.barplot(data=table, x=x, y=y, color=GREEN, ax=ax)
        ax.bar_label(ax.containers[0], fmt="%.0f", padding=3)
    ax.set(title=title, xlabel=x_label, ylabel="")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def overview_page(data, notes):
    st.title("☕ Starbucks Nutrition Analysis Using Decision Tree")
    st.write("Explore the nutrition of Starbucks drinks and estimate calories with "
             "a Decision Tree Regressor.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Records", len(data), border=True)
    col2.metric("Beverages", data["beverage"].nunique(), border=True)
    col3.metric("Categories", data["category"].nunique(), border=True)
    st.subheader("Objective")
    st.write("Let users compare drinks, see their nutritional values and understand how well "
             "a machine learning model can estimate calories.")
    st.subheader("Dataset and algorithm")
    st.write("**Dataset:** Nutrition facts for Starbucks Menu (Kaggle). It is a historical "
             "snapshot, so it may differ from today's menu.")
    st.write("**Algorithm:** Decision Tree Regressor, which predicts a number by asking a "
             "series of yes/no questions about the drink.")
    if notes:
        st.info("Data cleaning notes\n\n" + "\n".join(f"- {n}" for n in notes))


def explorer_page(data):
    st.title("Nutrition explorer")
    row = choose_drink(data, "explore")
    st.subheader(f"{row['beverage']}, {row['prep']}")
    available = [c for c in NUTRIENTS if c in data.columns]
    for start in range(0, len(available), 4):
        for box, name in zip(st.columns(4), available[start:start + 4]):
            label, unit = NUTRIENTS[name]
            box.metric(label, show_value(row[name], unit), border=True)
    st.caption("% DV means percentage of the recommended daily value.")


def prediction_page(data, model):
    st.title("Calorie prediction")
    st.write("Pick a drink. The model estimates its calories from its category, name, "
             "preparation and, where listed, sodium, cholesterol and caffeine.")
    row = choose_drink(data, "predict")
    if st.button("Predict calories", type="primary"):
        features = pd.DataFrame([row[model["features"]]])
        predicted = model["pipeline"].predict(features)[0]
        actual = row["calories"]
        col1, col2, col3 = st.columns(3)
        col1.metric("Actual (dataset)", f"{actual:.0f} kcal", border=True)
        col2.metric("Predicted (model)", f"{predicted:.0f} kcal", border=True)
        col3.metric("Predicted minus actual", f"{predicted - actual:+.0f} kcal", border=True)
        if row.name in model["test_index"]:
            st.success("This record was in the test set, so the model did not train on it.")
        else:
            st.info("This record was used for training, so the prediction is likely to look "
                    "better than it would for a new drink.")
        st.warning("The prediction is a model estimate, not a verified nutritional measurement.")


def analysis_page(data):
    st.title("Data analysis")
    preps = ["All preparations (average)"] + sorted(data["prep"].unique())
    choice = st.selectbox("Compare drinks at", preps,
                          help="Choose one size for a like-for-like comparison.")
    subset = data if choice == preps[0] else data[data["prep"] == choice]
    numbers = [c for c in NUTRIENTS if c in data.columns]
    drinks = subset.groupby("beverage", as_index=False)[numbers].mean()

    tab1, tab2, tab3, tab4 = st.tabs(["Calories", "Categories", "Sugar", "Fat"])
    with tab1:
        bar_chart(drinks.nlargest(10, "calories"), "calories", "beverage",
                  "Top 10 highest-calorie drinks", "Calories (kcal)")
        bar_chart(drinks.nsmallest(10, "calories"), "calories", "beverage",
                  "Top 10 lowest-calorie drinks", "Calories (kcal)")
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.histplot(subset["calories"], bins=20, color=GREEN, ax=ax)
        ax.set(title="Calorie distribution", xlabel="Calories (kcal)", ylabel="Number of records")
        st.pyplot(fig)
        plt.close(fig)
    with tab2:
        means = (subset.groupby("category", as_index=False)["calories"].mean()
                 .sort_values("calories", ascending=False))
        bar_chart(means, "calories", "category", "Average calories by category", "Calories (kcal)")

    names = sorted(drinks["beverage"])
    for tab, columns, title in ((tab3, ["sugars"], "Sugar"),
                                (tab4, ["total_fat", "saturated_fat"], "Fat")):
        with tab:
            columns = [c for c in columns if c in drinks.columns]
            if not columns:
                st.info(f"This dataset has no {title.lower()} column.")
                continue
            default = drinks.dropna(subset=columns[:1]).nlargest(8, columns[0])["beverage"]
            picked = st.multiselect("Beverages to compare", names, default=list(default),
                                    key=f"{title}_{choice}")
            if not picked:
                st.info("Select at least one beverage.")
                continue
            long = drinks[drinks["beverage"].isin(picked)].melt(
                "beverage", columns, "type", "grams")
            long["type"] = long["type"].map(lambda c: NUTRIENTS[c][0])
            bar_chart(long, "grams", "beverage", f"{title} comparison", "Grams",
                      hue="type" if len(columns) > 1 else None)


def performance_page(model):
    st.title("Model performance")
    col1, col2 = st.columns(2)
    col1.metric("Training records", model["train_size"], border=True)
    col2.metric("Testing records", model["test_size"], border=True)
    metrics = model["metrics"]
    for box, (name, value) in zip(st.columns(4), metrics.items()):
        label = "R²" if name == "R2" else name
        box.metric(label, f"{value:.3f}" if name == "R2" else f"{value:.2f}", border=True)

    st.subheader("What these results mean")
    st.markdown(f"""
- **MAE:** predictions are off by about **{metrics['MAE']:.0f} calories** on average.
- **MSE:** the average squared error. Big mistakes count much more.
- **RMSE:** the square root of MSE, in calories: **{metrics['RMSE']:.0f}**.
- **R²:** the model explains about **{metrics['R2']:.0%}** of the calorie variation
  in the test set. 1.0 is perfect; 0 is no better than always guessing the average.
""")
    unseen = model["unseen_metrics"]
    if unseen:
        st.info("Second check (5-fold grouped cross-validation): when all sizes of a drink "
                f"are hidden during training, MAE is {unseen['MAE']:.0f} calories and R² is "
                f"{unseen['R2']:.3f}. It scores every row, so it can differ from the single "
                "test split above.")

    st.subheader("Actual vs predicted (test set)")
    results = model["results"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(results["actual"], results["predicted"], color=GREEN)
    limit = results.max().max() * 1.05
    ax.plot([0, limit], [0, limit], "--", color=BROWN, label="Perfect prediction")
    ax.set(xlabel="Actual calories", ylabel="Predicted calories")
    ax.legend()
    st.pyplot(fig, width="content")
    plt.close(fig)

    st.subheader("Decision Tree configuration")
    st.json(TREE_SETTINGS)
    st.write("**Input features:** " + ", ".join(model["features"]))
    st.caption("Fat, carbohydrates, sugars and protein are left out because calories are "
               "largely calculated from them.")


def preview_page(raw, data):
    st.title("Dataset preview")
    st.write(f"**Original file:** {raw.shape[0]} rows × {raw.shape[1]} columns. "
             f"**After cleaning:** {data.shape[0]} rows × {data.shape[1]} columns.")
    st.dataframe(raw.head(20), width="stretch")
    st.subheader("Column names")
    st.write(", ".join(f"`{c.strip()}`" for c in raw.columns))
    st.subheader("Missing values after cleaning")
    st.dataframe(data.isna().sum().rename("missing values"), width="stretch")
    st.subheader("Descriptive statistics")
    st.dataframe(data.describe().T.round(2), width="stretch")


def main():
    try:
        raw, data, notes = get_data(find_data_file().stat().st_mtime)
        model = get_model(data)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        st.error(str(error))
        st.stop()

    pages = {
        "Overview": lambda: overview_page(data, notes),
        "Nutrition explorer": lambda: explorer_page(data),
        "Calorie prediction": lambda: prediction_page(data, model),
        "Data analysis": lambda: analysis_page(data),
        "Model performance": lambda: performance_page(model),
        "Dataset preview": lambda: preview_page(raw, data),
    }
    st.sidebar.title("☕ Navigation")
    choice = st.sidebar.radio("Go to", list(pages), label_visibility="collapsed")
    pages[choice]()


main()
