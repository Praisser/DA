"""
Program 5
Question: Implement one-way ANOVA and two-way ANOVA in Python.
"""

import scipy.stats as stats
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols

# One-Way ANOVA
group1 = [6, 8, 4]
group2 = [8, 12, 9]
group3 = [13, 9, 11]

f_statistic, p_value = stats.f_oneway(group1, group2, group3)

print("One-Way ANOVA Results")
print(f"F-statistic: {f_statistic:.3f}")
print(f"P-value: {p_value:.4f}")

alpha = 0.05
if p_value < alpha:
    print("Reject Null Hypothesis: Significant difference exists between group means.")
else:
    print("Fail to Reject Null Hypothesis: No significant difference between group means.")

# Two-Way ANOVA
data = {
    'Score': [85, 90, 78, 88, 92, 76, 80, 84, 79, 91, 95, 85],
    'Gender': ['Male', 'Male', 'Male', 'Male', 'Male', 'Female', 'Female', 'Female', 'Female', 'Female', 'Female', 'Female'],
    'Method': ['A', 'A', 'B', 'B', 'C', 'A', 'A', 'B', 'B', 'C', 'C', 'C']
}

df = pd.DataFrame(data)
model = ols('Score ~ C(Gender) + C(Method) + C(Gender):C(Method)', data=df).fit()
anova_table = sm.stats.anova_lm(model, typ=2)

print("
Two-Way ANOVA Results")
print(anova_table)
