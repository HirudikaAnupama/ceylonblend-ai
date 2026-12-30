"""
CeylonBlend AI - the engine of the app.

It uses the same calculation as the notebook:
    1. load_prices()    read the extracted auction prices
    2. predict()        LightGBM forecast for the next 4 weeks + its past errors
    3. make_futures()   possible price futures
    4. Planner          score a plan, run the hybrid GA, make the greedy plan
"""
import os
import random

import numpy as np
import pandas as pd
from deap import base, creator, tools
from lightgbm import LGBMRegressor
from sklearn.covariance import LedoitWolf

PLAN_WEEK = 56                       # we stand after week 56 and plan weeks 57-60
WEEKS = [57, 58, 59, 60]
BLENDS = ["Premium", "Standard", "Economy"]
QUALITY = np.array([75, 60, 45])     # minimum quality score of each blend (assumption)
ORIGIN_MIN = np.array([0.5, 0.3, 0.5])   # high, high, low grown share (assumption)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "prices_weekly.csv")

# tea name, name on the screen, kg in one lot, most lots we can win per week, origin
TEAS = pd.DataFrame([
    ["western BOP high best",         "Western BOP (best)",           967,  5, "high"],
    ["western BOPF high best",        "Western BOPF (best)",          967,  5, "high"],
    ["western BOP high below_best",   "Western BOP (below best)",     967,  5, "high"],
    ["western BOPF high below_best",  "Western BOPF (below best)",    967,  5, "high"],
    ["western BOPF high others",      "Western BOPF (others)",        967,  5, "high"],
    ["uva BOP high best",             "Uva BOP (best)",               967,  5, "high"],
    ["uda_pussellawa BOP high best",  "Uda Pussellawa BOP (best)",    967,  5, "high"],
    ["medium BOP medium best",        "Medium BOP (best)",            411, 10, "medium"],
    ["medium BOPF medium best",       "Medium BOPF (best)",           411, 10, "medium"],
    ["medium BOP medium others",      "Medium BOP (others)",          411, 10, "medium"],
    ["low OP1 low best",              "Low-grown OP1 (best)",         408, 10, "low"],
    ["low BOP1 low best",             "Low-grown BOP1 (best)",        408, 10, "low"],
    ["low PEKOE low best",            "Low-grown PEKOE (best)",       408, 10, "low"],
    ["low PEKOE low below_best",      "Low-grown PEKOE (below best)", 408, 10, "low"],
    ["low OPA low below_best",        "Low-grown OPA (below best)",   408, 10, "low"],
    ["low OPA low others",            "Low-grown OPA (others)",       408, 10, "low"],
    ["low FBOP low best",             "Low-grown FBOP (best)",        480, 10, "low"],
    ["low FBOPF1 low best",           "Low-grown FBOPF1 (best)",      480, 10, "low"],
    ["low FBOP1 low below_best",      "Low-grown FBOP1 (below best)", 480, 10, "low"],
    ["low BOPF low others",           "Low-grown BOPF (others)",      480, 10, "low"],
], columns=["tea", "name", "lot_kg", "max_lots", "origin"])


# ------------------------------------------------------------------ 1. DATA
def load_prices():
    """Table with one row per week and one column per tea (117 teas)."""
    p = pd.read_csv(DATA)
    p["tea"] = p.segment + " " + p.grade + " " + p.elevation + " " + p.tier
    table = p.pivot(index="week", columns="tea", values="price")
    return table.loc[:, table.notna().mean() >= 0.8].ffill()


def quality_scores(table):
    """Half from the broker's tier, half from the price rank (only prices up to the planning day)."""
    tier = {"best": 75, "below_best": 50, "others": 25}
    rank = table.loc[:PLAN_WEEK].median().rank(pct=True) * 100
    return np.array([0.5 * tier[t.split()[-1]] + 0.5 * rank[t] for t in TEAS.tea])


# ------------------------------------------------------------ 2. PREDICTION
def predict(table):
    """Walk-forward LightGBM. Returns the forecast (20 teas x 4 weeks) and the past errors."""
    L = np.log(table)
    change = L.diff()
    rows = []
    for h in [1, 2, 3, 4]:                              # h = weeks ahead
        f = pd.DataFrame({
            "last_change": change.stack(),
            "gap_to_mean": (L - L.expanding(4).mean()).stack(),
            "gap_to_ma4":  (L - L.rolling(4).mean()).stack(),
            "volatility":  change.expanding(3).std().stack(),
            "log_price":   L.stack(),
            "target":      (L.shift(-h) - L).stack(),   # what we want to predict
        })
        f["h"] = h
        rows.append(f)
    data = pd.concat(rows).rename_axis(["week", "tea"]).reset_index()
    data = data.dropna(subset=["gap_to_mean", "gap_to_ma4", "volatility"])
    features = ["last_change", "gap_to_mean", "gap_to_ma4", "volatility", "log_price", "h"]

    results = []
    for week in range(24, PLAN_WEEK + 1):
        train = data[(data.week + data.h <= week) & data.target.notna()]    # only the past
        test = data[data.week == week].copy()
        model = LGBMRegressor(objective="l1", n_estimators=100, learning_rate=0.04, num_leaves=7,
                              min_child_samples=100, reg_lambda=20, random_state=1, verbose=-1)
        model.fit(train[features], train.target)
        test["pred"] = model.predict(test[features])
        results.append(test)
    results = pd.concat(results)

    now = results[results.week == PLAN_WEEK]
    forecast = (now.assign(price=np.exp(now.log_price + now.pred))
                   .pivot(index="tea", columns="h", values="price").loc[TEAS.tea].values)
    past = results[results.week + 4 <= PLAN_WEEK]
    errors = (past.assign(e=past.target - past.pred)
                  .pivot(index="week", columns=["tea", "h"], values="e")
                  [[(t, h) for t in TEAS.tea for h in [1, 2, 3, 4]]].values)
    return forecast, errors


# ------------------------------------------------------------- 3. SIMULATOR
def make_futures(forecast, errors, n, seed):
    """Future price = forecast x a random, realistic mistake. Shape: n futures x 20 teas x 4 weeks."""
    sd = np.sqrt((errors ** 2).mean(axis=0)) + 0.005
    cov = LedoitWolf(assume_centered=True).fit(errors / sd).covariance_ * np.outer(sd, sd)
    noise = np.random.default_rng(seed).multivariate_normal(np.zeros(80), cov, size=n)
    return forecast * np.exp(noise - np.diag(cov) / 2).reshape(n, 20, 4)


# ----------------------------------------------------- 4. GENETIC ALGORITHM
if not hasattr(creator, "FitMin"):
    creator.create("FitMin", base.Fitness, weights=(-1.0,))      # -1 = minimise
if not hasattr(creator, "Plan"):
    creator.create("Plan", np.ndarray, fitness=creator.FitMin)


class Planner:
    """Finds a buying plan for one set of orders."""

    def __init__(self, order, risk, forecast, futures, quality):
        self.order = np.array(order)                 # kg for Premium, Standard, Economy
        self.risk = risk                             # risk weight (lambda)
        self.forecast, self.futures, self.q = forecast, futures, quality
        self.lot, self.cap = TEAS.lot_kg.values, TEAS.max_lots.values
        high, low = (TEAS.origin == "high").values, (TEAS.origin == "low").values
        self.origin = np.array([high, high, low]).T
        self.pick, self.rng = random.Random(1), np.random.RandomState(1)     # random numbers of this planner only
        self.budget = self.order.sum() * forecast.mean() * 1.05
        self.LOW = np.r_[np.zeros(240), np.full(20, 0.90)]                             # lowest gene values
        self.UP = np.r_[np.repeat(self.cap, 12), np.full(20, 1.30)].astype(float)     # highest gene values

    # ---- chromosome and fitness ----
    def decode(self, genes):
        """260 genes -> lots (tea x week x blend) and 20 bid limits."""
        return np.rint(genes[:240]).reshape(20, 4, 3), genes[240:]

    def auction_cost(self, lots, limits, prices):
        """Play the 4 weeks in every future. Too expensive = wait. Week 4 = must buy."""
        want, carry, cost = lots.sum(axis=2), np.zeros((len(prices), 20)), np.zeros(len(prices))
        for w in range(4):
            need = want[:, w] + carry
            if w < 3:
                ok = prices[:, :, w] <= limits * self.forecast[:, w]
                buy = np.where(ok, np.minimum(need, self.cap), 0)
                carry = need - buy
                cost += (buy * self.lot * prices[:, :, w]).sum(axis=1)
            else:
                extra = np.maximum(0, need - self.cap)      # lots above our share cost 10% more
                cost += ((need + 0.1 * extra) * self.lot * prices[:, :, w]).sum(axis=1)
        return cost

    def rule_sizes(self, lots, mean_cost):
        """Size of every broken rule. 0 means the rule is kept."""
        lot, cap, order = self.lot, self.cap, self.order
        kg = lots.sum(axis=1) * lot[:, None]
        total = np.maximum(kg.sum(axis=0), 1)
        return np.concatenate([
            np.maximum(0, order * 0.999 - total) / order,                              # not enough tea
            np.maximum(0, total - order * 1.03) / order,                               # too much tea
            np.maximum(0, QUALITY - (kg * self.q[:, None]).sum(axis=0) / total) / 10,  # quality too low
            np.maximum(0, ORIGIN_MIN - (kg * self.origin).sum(axis=0) / total),        # wrong origin mix
            np.maximum(0, kg / total - 0.35).sum(axis=0),                              # one tea max 35%
            [(np.maximum(0, lots.sum(axis=2) - cap[:, None]) * lot[:, None]).sum() / order.sum()],
            [max(0, mean_cost - self.budget) / self.budget]])

    def broken_rules(self, genes):
        """Names of the rules that a plan breaks."""
        names = [f"{b}: {r}" for r in ["not enough tea", "too much tea", "quality too low",
                                       "wrong origin mix", "one tea above 35%"] for b in BLENDS]
        names += ["more lots than we can win", "over the budget"]
        lots, limits = self.decode(genes)
        v = self.rule_sizes(lots, self.auction_cost(lots, limits, self.futures).mean())
        return [n for n, x in zip(names, v) if x > 1e-9]

    def fitness(self, genes):
        """Average cost + risk + penalties. Lower is better."""
        lots, limits = self.decode(genes)
        cost = self.auction_cost(lots, limits, self.futures)
        v = self.rule_sizes(lots, cost.mean())
        penalty = ((10 * v + 10 * v ** 2) * self.order.sum() * self.forecast.mean() / 3 + 50000 * (v > 1e-9)).sum()
        return cost.mean() + self.risk * cost.std() + penalty

    # ---- operators ----
    def random_plan(self):
        """Mostly zeros: add random lots until each blend is near its order."""
        lots = np.zeros((20, 4, 3))
        for b in range(3):
            some = self.rng.choice(20, self.rng.randint(5, 12), replace=False)
            kg = 0
            while kg < self.order[b]:
                t, w = self.rng.choice(some), self.rng.randint(4)
                lots[t, w, b] += 1
                kg += self.lot[t]
        return np.clip(np.r_[lots.ravel(), self.rng.uniform(0.9, 1.3, 20)], self.LOW, self.UP)

    def crossover(self, a, b):
        """Uniform crossover: each gene has a 50% chance to swap."""
        m = self.rng.random(260) < 0.5
        a[m], b[m] = b[m].copy(), a[m].copy()

    def move(self, x):
        """Shift one or more lots to another tea or week, or change a bid limit."""
        lot = self.lot
        if self.rng.random() < 0.12:
            x[240 + self.rng.randint(20)] += self.rng.normal(0, 0.06)
        on = np.flatnonzero(x[:240] >= 0.5)
        if len(on):
            i = self.rng.choice(on)
            t, w, b = np.unravel_index(i, (20, 4, 3))
            k = self.rng.randint(1, int(round(x[i])) + 1)
            t2 = t if self.rng.random() < 0.3 else self.rng.randint(20)
            x[i] -= k
            x[np.ravel_multi_index((t2, self.rng.randint(4), b), (20, 4, 3))] += max(1, round(k * lot[t] / lot[t2]))
        if self.rng.random() < 0.15:
            x[self.rng.randint(240)] += self.rng.choice([-1, 1])
        x[:] = np.clip(x, self.LOW, self.UP)

    def mutate(self, x):
        """Small random changes, so the GA can find new plans."""
        m = self.rng.random(260) < 3 / 260
        x[m] += self.rng.normal(0, 1, m.sum()) * np.where(np.flatnonzero(m) < 240, 1.2, 0.05)
        x[:] = np.clip(x, self.LOW, self.UP)
        if self.rng.random() < 0.7:
            self.move(x)

    def hill_climb(self, x, tries):
        """Try small moves and keep only the ones that improve the plan."""
        x = x.copy(); x[:240] = np.rint(x[:240]); f = self.fitness(x)
        for _ in range(tries):
            y = x.copy()
            for _ in range(self.rng.randint(1, 4)):
                self.move(y)
            fy = self.fitness(y)
            if fy < f:
                x, f = y, fy
        return x, f

    def tournament(self, pop, count):
        """Take 3 random plans, keep the best one, and repeat."""
        return [min((self.pick.choice(pop) for _ in range(3)), key=lambda x: x.fitness.values[0]) for _ in range(count)]

    def report(self, generation, pop, gain):
        """What the live view shows for one generation (million LKR)."""
        best = min(pop, key=lambda x: x.fitness.values[0])
        lots, limits = self.decode(np.array(best))
        cost = self.auction_cost(lots, limits, self.futures)
        mean, risk, fit = cost.mean(), self.risk * cost.std(), best.fitness.values[0]
        return {"Generation": generation, "Best plan": fit / 1e6,
                "Average of 60 plans": np.mean([x.fitness.values[0] for x in pop]) / 1e6,
                "Average cost": mean / 1e6, "Risk": risk / 1e6, "Penalties": max(0.0, fit - mean - risk) / 1e6,
                "Hill climbing gain": gain / 1e6}

    # ---- the hybrid GA ----
    def run_ga(self, seed=1, pop_size=60, generations=200, on_stage=None, on_generation=None):
        """Returns the best plan, its fitness and the best fitness of every generation.

        on_stage(generation, step) is called before each step, and on_generation(info) after each
        generation. The app uses them for the live view. They do not change the calculation."""
        stage = on_stage or (lambda g, step: None)
        stage(0, 0)
        self.pick, self.rng = random.Random(seed), np.random.RandomState(seed)   # own random numbers for this run
        pop = [creator.Plan(self.random_plan()) for _ in range(pop_size)]
        for x in pop: x.fitness.values = (self.fitness(x),)
        history = []
        if on_generation: on_generation(self.report(0, pop, 0.0))
        for g in range(generations):
            stage(g + 1, 1)
            parents = self.tournament(pop, pop_size - 2)         # 1. selection
            kids = [creator.Plan(np.array(x)) for x in parents]
            stage(g + 1, 2)
            for a, b in zip(kids[::2], kids[1::2]):                               # 2. crossover
                if self.pick.random() < 0.8: self.crossover(a, b)
            stage(g + 1, 3)
            for k in kids:                                                        # 3. mutation
                if self.pick.random() < 0.9: self.mutate(k)
                k.fitness.values = (self.fitness(k),)
            stage(g + 1, 4)
            pop = tools.selBest(pop, 2) + kids                                    # 4. elitism
            gain = 0.0
            if g % 10 == 9:                                                       # 5. hill climbing
                stage(g + 1, 5)
                i = int(np.argmin([x.fitness.values[0] for x in pop]))
                before = pop[i].fitness.values[0]
                better, f = self.hill_climb(np.array(pop[i]), 1500)
                pop[i] = creator.Plan(better); pop[i].fitness.values = (f,)
                gain = before - f
            history.append(min(x.fitness.values[0] for x in pop))
            if on_generation: on_generation(self.report(g + 1, pop, gain))
        best = tools.selBest(pop, 1)[0]
        return np.array(best), best.fitness.values[0], history

    # ---- a simple buyer, for comparison ----
    def greedy_plan(self):
        """Always take the cheapest tea that is good enough."""
        lots, left = np.zeros((20, 4, 3)), np.repeat(self.cap[:, None], 4, 1).astype(float)
        offers = sorted((self.forecast[t, w], t, w) for t in range(20) for w in range(4))
        for b in range(3):
            kg, s = np.zeros(20), ORIGIN_MIN[b]
            def take(allowed, goal, count):
                for _, t, w in offers:
                    while (allowed[t] and left[t, w] >= 1 and kg[count].sum() < goal
                           and kg[t] + self.lot[t] <= 0.35 * self.order[b]):
                        lots[t, w, b] += 1; left[t, w] -= 1; kg[t] += self.lot[t]
            take(self.origin[:, b] & (self.q >= QUALITY[b] - 5), s * self.order[b] * 1.03, self.origin[:, b])
            take(self.q >= QUALITY[b] + 5 * s / (1 - s), self.order[b], np.ones(20, bool))
        return np.r_[lots.ravel(), np.full(20, 1.30)]

    # ---- tables for the screens ----
    def plan_table(self, genes):
        """The buying plan: one row for each week, tea and blend."""
        lots, limits = self.decode(genes)
        return pd.DataFrame([[WEEKS[w], TEAS["name"][t], BLENDS[b], int(lots[t, w, b]),
                              int(lots[t, w, b] * self.lot[t]), round(limits[t] * self.forecast[t, w])]
                             for w in range(4) for t in range(20) for b in range(3) if lots[t, w, b] > 0],
                            columns=["Week", "Tea", "Blend", "Lots", "Kg", "Highest price (LKR/kg)"])

    def blend_table(self, genes):
        """Does each blend have enough tea and enough quality?"""
        kg = self.decode(genes)[0].sum(axis=1) * self.lot[:, None]
        total = np.maximum(kg.sum(axis=0), 1)
        return pd.DataFrame({"Blend": BLENDS, "Order (kg)": self.order, "Bought (kg)": kg.sum(axis=0).astype(int),
                             "Quality needed": QUALITY,
                             "Quality": ((kg * self.q[:, None]).sum(axis=0) / total).round(1)})

    def recipe_table(self, genes):
        """Share of each tea in each blend (%)."""
        kg = self.decode(genes)[0].sum(axis=1) * self.lot[:, None]
        r = pd.DataFrame(kg / np.maximum(kg.sum(axis=0), 1) * 100, index=TEAS["name"], columns=BLENDS).round(1)
        r.index.name = "Tea"
        return r[r.sum(axis=1) > 0]

    def test(self, genes, new_futures, actual):
        """Cost of a plan in new futures and at the real prices of the hidden weeks (million LKR)."""
        lots, limits = self.decode(genes)
        c = self.auction_cost(lots, limits, new_futures)
        return {"Average cost": c.mean() / 1e6, "Risk (std)": c.std() / 1e6,
                "Rules broken": len(self.broken_rules(genes)),
                "Cost at real prices": self.auction_cost(lots, limits, actual[None])[0] / 1e6}
