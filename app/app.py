"""
CeylonBlend AI - the screens of the app.
Start it with:  streamlit run app.py
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import engine as e

st.set_page_config(page_title="CeylonBlend AI", page_icon="🍃", layout="wide")
GREEN, ORANGE, GREY = "#1F6F54", "#D9772B", "#9AA5A0"


@st.cache_data(show_spinner="Reading the prices, training LightGBM and making the futures...")
def prepare():
    """Runs once when the app opens. The results are kept in memory."""
    table = e.load_prices()
    forecast, errors = e.predict(table)
    return {"table": table, "quality": e.quality_scores(table), "forecast": forecast,
            "futures": e.make_futures(forecast, errors, 200, 42),            # used by the GA
            "new_futures": e.make_futures(forecast, errors, 5000, 7),        # used only for testing
            "actual": table.loc[57:60, e.TEAS.tea].values.T}                 # hidden real prices


d = prepare()
st.title("CeylonBlend AI")
st.write("Smart tea buying and blending for the Colombo Tea Auction. "
         "Machine learning predicts the prices, a simulator makes 200 possible futures, "
         "and a genetic algorithm finds a cheap and safe buying plan.")
tab_prices, tab_plan, tab_compare = st.tabs(["1. Prices", "2. Make a plan", "3. Compare"])

# ------------------------------------------------------------ SCREEN 1: PRICES
with tab_prices:
    name = st.selectbox("Choose a tea", e.TEAS["name"])
    t = int(e.TEAS.index[e.TEAS["name"] == name][0])

    a, b, c, f = st.columns(4)
    a.metric("Price now (week 56)", f"{d['table'].loc[56, e.TEAS.tea[t]]:,.0f} LKR")
    b.metric("Forecast for week 57", f"{d['forecast'][t, 0]:,.0f} LKR")
    c.metric("Quality score", f"{d['quality'][t]:.1f} / 100")
    f.metric("One lot", f"{e.TEAS.lot_kg[t]} kg")

    past = pd.DataFrame({"Week": d["table"].index, "Price": d["table"][e.TEAS.tea[t]].values, "Line": "Past price"})
    past = past[past.Week <= 56].dropna()
    low, high = np.quantile(d["futures"][:, t], [0.1, 0.9], axis=0)
    future = pd.DataFrame({"Week": e.WEEKS, "Price": d["forecast"][t], "Low": low, "High": high, "Line": "ML forecast"})

    y = alt.Y("Price:Q", title="Price (LKR per kg)", scale=alt.Scale(zero=False))
    x = alt.X("Week:Q", title="Week (50 = last sale of 2025)", scale=alt.Scale(domain=[14, 61], nice=False),
              axis=alt.Axis(format="d"))
    area = alt.Chart(future).mark_area(color=ORANGE, opacity=0.2).encode(
        x=x, y=alt.Y("Low:Q", scale=alt.Scale(zero=False)), y2="High:Q")
    lines = alt.Chart(pd.concat([past, future])).mark_line(strokeWidth=2.5).encode(
        x=x, y=y, color=alt.Color("Line:N", title=None, legend=alt.Legend(orient="top"),
                                  scale=alt.Scale(domain=["Past price", "ML forecast"], range=[GREEN, ORANGE])),
        tooltip=["Week", alt.Tooltip("Price:Q", format=",.0f"), "Line"])
    st.altair_chart(area + lines, height=380)
    st.caption("The light orange area holds the middle 80% of the 200 simulated futures. "
               "The real price can still go outside it.")

# ------------------------------------------------------- SCREEN 2: MAKE A PLAN
with tab_plan:
    st.subheader("Your orders")
    a, b, c, f = st.columns(4)
    order = (a.number_input("Premium (kg)", 15000, 25000, 20000, 1000),
             b.number_input("Standard (kg)", 20000, 50000, 40000, 1000),
             c.number_input("Economy (kg)", 30000, 75000, 60000, 1000))
    risk = f.slider("Risk weight", 0.0, 3.0, 1.0, 0.5, help="0 = only look for a low cost. 3 = be very careful.")

    if st.button("Run the genetic algorithm", type="primary"):
        planner = e.Planner(order, risk, d["forecast"], d["futures"], d["quality"])
        bar = st.progress(0.0, "Starting with 60 random plans...")

        def on_step(g, best):
            if g % 5 == 0:
                bar.progress(g / 200, f"Generation {g} of 200 | best fitness {best / 1e6:.2f} million LKR")

        best, fit, history = planner.run_ga(seed=1, on_step=on_step)
        bar.empty()
        st.session_state.run = {"planner": planner, "best": best, "fit": fit, "history": history,
                                "order": order, "risk": risk}

    if "run" not in st.session_state:
        st.info("Set your orders, then click the button. It takes about 10 to 30 seconds.")
    else:
        r = st.session_state.run
        planner, best = r["planner"], r["best"]
        if (order, risk) != (r["order"], r["risk"]):
            st.warning("You changed the orders or the risk weight. Click the button again to update the plan.")
        broken, plan = planner.broken_rules(best), planner.plan_table(best)
        result = planner.test(best, d["new_futures"], d["actual"])

        st.subheader("The best plan")
        a, b, c, f = st.columns(4)
        a.metric("Best fitness", f"{r['fit'] / 1e6:.2f} M LKR", help="Average cost + risk + penalties. Lower is better.")
        b.metric("Expected cost", f"{result['Average cost']:.2f} M LKR", help="Average over 5,000 new futures")
        c.metric("Lots to buy", f"{plan.Lots.sum()}")
        f.metric("Rules broken", len(broken))
        if broken:
            st.error("This plan breaks a rule: " + ", ".join(broken) + ". Try a smaller order.")
        else:
            st.success("The plan keeps every rule.")

        st.write("**What to buy**")
        week = st.segmented_control("Week", ["All"] + e.WEEKS, default="All")
        show = plan if week in (None, "All") else plan[plan.Week == week]
        st.dataframe(show, hide_index=True)
        st.caption("If the auction price is above the highest price, wait for the next week. In week 60, buy what is left.")
        st.download_button("Download the plan (CSV)", plan.to_csv(index=False), "buying_plan.csv", "text/csv")

        a, b = st.columns(2)
        with a:
            st.write("**Order and quality of each blend**")
            st.dataframe(planner.blend_table(best), hide_index=True)
            st.write("**How the GA improved the plan**")
            h = pd.DataFrame({"Generation": range(1, 201), "Best fitness": np.array(r["history"]) / 1e6})
            st.altair_chart(alt.Chart(h).mark_line(color=GREEN, strokeWidth=2.5).encode(
                x=alt.X("Generation:Q"),
                y=alt.Y("Best fitness:Q", title="Best fitness (million LKR)", scale=alt.Scale(zero=False)),
                tooltip=["Generation", alt.Tooltip("Best fitness:Q", format=".2f")]), height=260)
        with b:
            st.write("**Blend recipes: share of each tea (%)**")
            st.dataframe(planner.recipe_table(best), height=480)

# ----------------------------------------------------------- SCREEN 3: COMPARE
with tab_compare:
    if "run" not in st.session_state:
        st.info("First make a plan on screen 2.")
    else:
        r = st.session_state.run
        planner = r["planner"]
        st.write(f"Orders: Premium {r['order'][0]:,} kg, Standard {r['order'][1]:,} kg, "
                 f"Economy {r['order'][2]:,} kg | risk weight {r['risk']:.1f}")
        ga = planner.test(r["best"], d["new_futures"], d["actual"])
        greedy = planner.test(planner.greedy_plan(), d["new_futures"], d["actual"])
        saving = round(greedy["Cost at real prices"], 2) - round(ga["Cost at real prices"], 2)

        a, b, c = st.columns(3)
        a.metric("GA plan at real prices", f"{ga['Cost at real prices']:.2f} M LKR")
        b.metric("Greedy buyer at real prices", f"{greedy['Cost at real prices']:.2f} M LKR")
        c.metric("Difference", f"{abs(saving):.2f} M LKR",
                 f"GA is {abs(saving) / greedy['Cost at real prices'] * 100:.1f}% {'cheaper' if saving > 0 else 'more expensive'}",
                 delta_color="normal" if saving > 0 else "inverse", delta_arrow="off")
        if ga["Rules broken"] or greedy["Rules broken"]:
            st.warning("One of the plans breaks a rule, so this is not a fair comparison. See the table below.")

        both = pd.DataFrame([{"Method": "Hybrid GA", **ga}, {"Method": "Greedy buyer", **greedy}])
        bars = alt.Chart(both).encode(y=alt.Y("Method:N", title=None, sort=None),
                                      x=alt.X("Cost at real prices:Q", title="Cost at the real prices (million LKR)"))
        st.altair_chart(bars.mark_bar(size=34).encode(color=alt.Color("Method:N", legend=None, scale=alt.Scale(
                            domain=["Hybrid GA", "Greedy buyer"], range=[GREEN, GREY])))
                        + bars.mark_text(align="left", dx=6, fontSize=14).encode(
                            text=alt.Text("Cost at real prices:Q", format=".1f")), height=170)
        st.dataframe(both.round(2), hide_index=True)
        st.caption("Average cost and risk use 5,000 new futures (million LKR). The real prices are from weeks 57 to 60. "
                   "The GA never saw them. This is one test period only, so the saving is not a promise.")
