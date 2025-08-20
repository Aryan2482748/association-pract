from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import pandas as pd

groceries = [
    ['milk', 'bread', 'eggs'],
    ['milk', 'cookies'],
    ['bread', 'butter'],
    ['milk', 'bread', 'butter'],
    ['beer', 'diapers'],
    ['milk', 'diapers', 'beer', 'bread'],
    ['bread', 'cookies'],
    ['milk', 'bread', 'butter', 'eggs'],
    ['milk', 'bread', 'diapers']
]

# One-hot encode
encoder = TransactionEncoder()
onehot = encoder.fit(groceries).transform(groceries)
df = pd.DataFrame(onehot, columns=encoder.columns_)

# Frequent itemsets
frequent_itemsets = apriori(df, min_support=0.2, use_colnames=True)

# All rules
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.6)
print("\n📊 All Association Rules:")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

# Strong rules (note: column is 'confidence', not 'Confidence')
strong_rules = rules[rules['confidence'] >= 0.8]
print("\n💡 Strong Rules (Confidence ≥ 0.8):")
print(strong_rules[['antecedents', 'consequents', 'confidence', 'lift']])

# Top 3 by lift
top3 = strong_rules.sort_values(by='lift', ascending=False).head(3)
print("\n🥇 Top 3 Rules by Lift:")
print(top3[['antecedents', 'consequents', 'confidence', 'lift']])
