"""Check that the app gives the same numbers as the notebook. Run: python test_engine.py"""
import engine as e

table = e.load_prices()
forecast, errors = e.predict(table)
futures = e.make_futures(forecast, errors, 200, 42)
new_futures = e.make_futures(forecast, errors, 5000, 7)
actual = table.loc[57:60, e.TEAS.tea].values.T

p = e.Planner([20000, 40000, 60000], 1.0, forecast, futures, e.quality_scores(table))
best, fit, history = p.run_ga(seed=1)
ga, greedy = p.test(best, new_futures, actual), p.test(p.greedy_plan(), new_futures, actual)

checks = [("Teas in the table", table.shape[1], 117), ("Best fitness", fit / 1e6, 144.60),
          ("GA average cost", ga["Average cost"], 141.34), ("GA risk", ga["Risk (std)"], 3.51),
          ("GA at real prices", ga["Cost at real prices"], 144.28), ("GA rules broken", ga["Rules broken"], 0),
          ("Greedy at real prices", greedy["Cost at real prices"], 156.99),
          ("Total lots", p.plan_table(best).Lots.sum(), 230)]
for name, got, want in checks:
    print(f"{'OK  ' if abs(got - want) < 0.01 else 'DIFF'} {name}: {got:.2f} (notebook {want})")
