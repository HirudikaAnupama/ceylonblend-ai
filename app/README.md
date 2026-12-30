# CeylonBlend AI app

A small app that makes a tea buying plan for the next four Colombo tea auctions.

## How to run
Open a terminal in this folder, with the Python environment active.

```
pip install -r requirements.txt
streamlit run app.py
```

The app opens in the browser (http://localhost:8501). Press Ctrl + C in the terminal to stop it.

## Files
| File | Job |
|---|---|
| app.py | The three screens: prices, make a plan, compare |
| engine.py | Price prediction, simulator and genetic algorithm (same calculation as the notebook) |
| data/prices_weekly.csv | Prices extracted from the broker reports by the notebook |
| test_engine.py | Checks that the app gives the same numbers as the notebook |
| .streamlit/config.toml | Colours of the app |

## Check the results
```
python test_engine.py
```
Every line should say OK. With the default orders and risk weight 1, the best fitness is 144.60 million LKR.

## Limits
- The app plans one fixed period: weeks 57 to 60 (sales 7 to 10 of 2026).
- The orders, quality rules and buying limits are assumptions.
- For new weeks, the prices must be extracted again with the notebook and the planning week changed in engine.py.
