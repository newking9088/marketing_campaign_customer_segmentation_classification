"""Choose how many people to call, and see how many subscribers that reaches.

Run it with: uv run streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st

import evaluate

TESTS = {
    "A random sample of calls": "random",
    "The latest calls, as in a real campaign": "latest",
}
SHOWN = {
    "age": "Age",
    "job": "Job",
    "education": "Education",
    "poutcome": "Last campaign",
    "previous": "Earlier calls",
    "month": "Month",
}


@st.cache_data(show_spinner="Fitting the model. This takes about ten seconds.")
def ranked(kind):
    """Test customers with both rankings, as the position of each customer in the queue."""
    fitted = evaluate.fit(kind)
    rows = fitted["rows"]["test"]
    customers = fitted["features"].iloc[rows].reset_index(drop=True)
    table = customers[list(SHOWN)].rename(columns=SHOWN)
    table["Chance to subscribe"] = fitted["model"].predict_proba(customers)[:, 1]
    table["Subscribed"] = fitted["subscribed"].iloc[rows].to_numpy() == 1
    ties = np.random.default_rng(evaluate.SEED).random(len(table))
    for name, scores in (
        ("model", table["Chance to subscribe"]),
        ("rule", evaluate.past_subscribers_first(customers)),
    ):
        place = np.empty(len(table), dtype=int)
        place[np.lexsort((ties, -np.asarray(scores)))] = np.arange(1, len(table) + 1)
        table[name] = place
    return table, fitted["chosen"]


def curve(table):
    """Share of subscribers reached after each percent of calls."""
    shares = np.arange(0, 101)
    calls = np.round(shares / 100 * len(table)).astype(int)
    lines = {}
    for name, label in (("model", "Model"), ("rule", "Past subscribers first")):
        found = table.sort_values(name)["Subscribed"].cumsum().to_numpy()
        lines[label] = [100 * (found[n - 1] if n else 0) / found[-1] for n in calls]
    lines["No ranking"] = shares
    return pd.DataFrame(lines, index=pd.Index(shares, name="Share of customers called (%)"))


st.set_page_config(page_title="Who to call first", layout="wide")
st.title("Who to call first")
st.write(
    "A bank can't call everyone. Choose how many customers to call, and compare the model with "
    "a rule that needs no model: call past subscribers first."
)
left, right = st.columns(2)
test = left.radio("Test the ranking on", list(TESTS))
share = right.slider("Share of customers to call (%)", 1, 100, 10)

table, chosen = ranked(TESTS[test])
calls = max(1, round(len(table) * share / 100))
total = int(table["Subscribed"].sum())
by_model = int(table.loc[table["model"] <= calls, "Subscribed"].sum())
by_rule = int(table.loc[table["rule"] <= calls, "Subscribed"].sum())

one, two, three = st.columns(3)
one.metric("Calls", f"{calls:,}", f"of {len(table):,} customers", "off", delta_arrow="off")
two.metric(
    "Subscribers reached by the model",
    f"{by_model:,}",
    f"{by_model / total:.0%} of all",
    "off",
    delta_arrow="off",
)
three.metric(
    "Reached by the rule", f"{by_rule:,}", f"{by_rule / total:.0%} of all", "off", delta_arrow="off"
)
if by_model < by_rule:
    st.warning("The simple rule reaches more subscribers here. Do not use the model for this.")

st.line_chart(
    curve(table),
    y_label="Share of subscribers reached (%)",
    color=["#0969da", "#bc4c00", "#818b98"],
)
st.subheader("First customers on the model's list")
st.dataframe(
    table.sort_values("model").head(min(calls, 100))[
        [*SHOWN.values(), "Chance to subscribe", "Subscribed"]
    ],
    hide_index=True,
    column_config={"Chance to subscribe": st.column_config.NumberColumn(format="percent")},
)
st.caption(
    f"The model is {chosen}, fitted on other customers. Call length is not used, because it is "
    "known only after the call. Data: Bank Marketing, UCI Machine Learning Repository, CC BY 4.0."
)
