# compute_stats.py   — run once, takes ~2 s
import pandas as pd, json
df = pd.read_csv('dataset.csv')
stats = {
    'kcal':  {'mu': float(df.kcal.mean()),               'sigma': float(df.kcal.std())},
    'macros':{
        'mu':    df[['fat','carbs','protein']].mean().tolist(),
        'sigma': df[['fat','carbs','protein']].std().tolist(),
    }
}
print(json.dumps(stats, indent=2))
with open('stats.json','w') as f: json.dump(stats, f)
