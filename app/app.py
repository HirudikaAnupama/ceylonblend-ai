"""
CeylonBlend AI - the screens of the app.
Start it with:  streamlit run app.py
"""
import time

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


STEPS = [("Start", "make 60 random plans"), ("Selection", "take 3 plans, keep the best"),
         ("Crossover", "mix two plans"), ("Mutation", "small random changes"),
         ("Elitism", "the best 2 plans survive"), ("Hill climbing", "every 10 generations: 1,500 small tries")]


def steps_view(active):
    """The six GA steps as boxes. The step that is running now is green."""
    boxes = ""
    for i, (title, text) in enumerate(STEPS):
        on = i == active
        boxes += (f"<div style='flex:1;min-width:130px;padding:10px 12px;border-radius:8px;"
                  f"border:1px solid {GREEN if on else '#D5DED9'};background:{GREEN if on else '#F1F6F3'};"
                  f"color:{'#FFFFFF' if on else '#1C2B25'}'><b>{i}. {title}</b><br>"
                  f"<span style='font-size:13px'>{text}</span></div>")
    return f"<div style='display:flex;flex-wrap:wrap;gap:8px;margin-bottom:8px'>{boxes}</div>"


def progress_chart(log):
    """Best plan and average plan in every generation."""
    data = pd.DataFrame(log)[["Generation", "Best plan", "Average of 60 plans"]].melt(
        "Generation", var_name="Line", value_name="Fitness")
    return alt.Chart(data).mark_line(strokeWidth=2.5).encode(
        x=alt.X("Generation:Q", scale=alt.Scale(domain=[0, 200])),
        y=alt.Y("Fitness:Q", title="Fitness (million LKR, log scale)", scale=alt.Scale(type="log", domain=[100, 5000], clamp=True),
                axis=alt.Axis(values=[100, 200, 500, 1000, 2000, 5000])),
        color=alt.Color("Line:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Best plan", "Average of 60 plans"], range=[GREEN, ORANGE])),
        tooltip=["Generation", "Line", alt.Tooltip("Fitness:Q", format=".2f")]).properties(height=300)


def parts_text(x):
    """The three parts of the fitness of the best plan."""
    return (f"**Best plan now:** cost {x['Average cost']:.2f} + risk {x['Risk']:.2f} + penalties {x['Penalties']:.2f} "
            f"= **fitness {x['Best plan']:.2f} million LKR** (lower is better)")


def key_moments(log):
    """The important moments of the run, as a table."""
    rows = [[0, "60 random plans are ready", log[0]["Best plan"], log[0]["Penalties"]]]
    ruled = log[0]["Penalties"] < 0.005
    for x in log[1:]:
        text = []
        if x["Hill climbing gain"] >= 0.05: text.append(f"hill climbing improved the best plan by {x['Hill climbing gain']:.2f}")
        if not ruled and x["Penalties"] < 0.005: text.append("the best plan now keeps every rule"); ruled = True
        if text: rows.append([x["Generation"], " and ".join(text).capitalize(), x["Best plan"], x["Penalties"]])
    if log[-1]["Generation"] == 200: rows.append([200, "Finished", log[-1]["Best plan"], log[-1]["Penalties"]])
    return pd.DataFrame(rows, columns=["Generation", "What happened", "Best fitness", "Penalties"]).round(2)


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

    slow = st.toggle("Slow start (shows every step of the first 5 generations)", value=True)
    clicked = st.button("Run the genetic algorithm", type="primary")
    if clicked:
        planner = e.Planner(order, risk, d["forecast"], d["futures"], d["quality"])
        live = st.container(border=True)                        # everything here changes while the GA runs
        live.write("**The genetic algorithm is working. Please do not change anything until it finishes.**")
        steps, bar, parts, chart = live.empty(), live.empty(), live.empty(), live.empty()
        log = []

        def on_stage(g, step):
            """Called before each GA step."""
            if (slow and g <= 5) or step == 5:
                steps.markdown(steps_view(step), unsafe_allow_html=True)
                time.sleep(0.6 if slow and g <= 10 else 0.1)

        def on_generation(x):
            """Called after each generation."""
            log.append(x)
            g = x["Generation"]
            if g <= 5 or g % 2 == 0:
                bar.progress(g / 200, f"Generation {g} of 200")
                parts.markdown(parts_text(x))
                chart.altair_chart(progress_chart(log), key=f"live{g}")
            if not (slow and g < 5) and g % 10 == 0:
                steps.markdown(steps_view(None), unsafe_allow_html=True)

        best, fit, history = planner.run_ga(seed=1, on_stage=on_stage, on_generation=on_generation)
        st.session_state.run = {"planner": planner, "best": best, "fit": fit, "log": log, "order": order, "risk": risk}
        st.rerun()                                              # clear the live view and show the result

    if "run" not in st.session_state:
        st.info("Set your orders, then click the button. It takes about 20 to 60 seconds, and you can watch every step.")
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
            st.altair_chart(progress_chart(r["log"]))
        with b:
            st.write("**Blend recipes: share of each tea (%)**")
            st.dataframe(planner.recipe_table(best), height=480)

        st.write("**Key moments of the run** (million LKR)")
        st.dataframe(key_moments(r["log"]), hide_index=True)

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
