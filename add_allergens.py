import pandas as pd, re, json

ALLERGENS = {
    'milk':   [r'\bmilk\b', r'\blact(?:ose|ic)\b', r'buttermilk', r'cheddar'],
    'egg':    [r'\begg\b',  r'albumin'],
    'peanut': [r'\bpeanut', r'\barachid'],
    'soy':    [r'\bsoy',    r'soja', r'soia'],
    'tree_nut': [r'almond', r'cashew', r'walnut', r'hazelnut', r'pistachio'],
    'gluten': [r'\bwheat\b',r'barley', r'rye', r'gluten'],
    'sesame': [r'sesame'],
    'fish':   [r'\bfish', r'salmon', r'tuna', r'anchovy'],
    'shellfish':[r'shrimp', r'prawn', r'lobster', r'crab'],
    'sulfite':[r'sulfite', r'sulphite']
}

df = pd.read_csv('dataset.csv')
def allergen_vec(text):
    text = str(text).lower()
    return {f'all_{k}': int(any(re.search(p, text) for p in pats))
            for k, pats in ALLERGENS.items()}

all_df = df['ingredients'].apply(allergen_vec).apply(pd.Series)
df = pd.concat([df, all_df], axis=1)
df.to_csv('dataset.csv', index=False)
print('✔  Allergen columns added')