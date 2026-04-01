"""
Program 7
Question: Implement the Apriori algorithm and generate association rules.
"""

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import time

transactions = [
    ["Milk", "Bread", "Eggs"],
    ["Milk", "nuts", "cookie", "Bread"],
    ["Milk", "nuts", "cookie", "Cola"],
    ["Bread", "Milk", "nuts", "cookie"],
    ["Bread", "Milk", "nuts", "Cola"],
    ["Milk", "Bread"],
    ["nuts", "cookie", "Cola"],
    ["Milk", "Cola", "Bread"],
    ["Bread", "nuts", "Milk", "cookie", "Cola"],
    ["Milk", "Bread", "nuts"]
]

print("--- Finding Top 10 Association Rules ---")

te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df = pd.DataFrame(te_ary, columns=te.columns_)

min_support_threshold = 0.08
frequent_itemsets = apriori(df, min_support=min_support_threshold, use_colnames=True)
print(f"
Found {len(frequent_itemsets)} frequent itemsets with minimum support {min_support_threshold}")

min_confidence_threshold = 0.2
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence_threshold)
top_10_rules = rules.sort_values(by='lift', ascending=False).head(10)

print("
--- Top 10 Association Rules (sorted by lift) ---")
print(top_10_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_string())

print("

--- Performance Analysis for Different Thresholds ---")
support_levels = [0.04, 0.08, 0.12]
confidence_levels = [0.1, 0.2, 0.3]
results = []

for support in support_levels:
    for confidence in confidence_levels:
        start_time = time.time()
        frequent_itemsets_perf = apriori(df, min_support=support, use_colnames=True)
        rules_perf = association_rules(frequent_itemsets_perf, metric="confidence", min_threshold=confidence)
        end_time = time.time()

        results.append({
            'Support': support,
            'Confidence': confidence,
            'Num_Frequent_Itemsets': len(frequent_itemsets_perf),
            'Num_Rules': len(rules_perf),
            'Time_Taken (s)': round(end_time - start_time, 5)
        })

performance_df = pd.DataFrame(results)
print(performance_df.to_string(index=False))
