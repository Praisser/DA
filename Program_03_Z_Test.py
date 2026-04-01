"""
Program 3
Question: Write a Python program to perform a Z-test and display the Z-score,
p-value, and decision.
"""

from scipy.stats import norm
import math

sample_mean = float(input("Enter the sample mean (x̄): "))
population_mean = float(input("Enter the population mean (μ): "))
population_std = float(input("Enter the population standard deviation (σ): "))
sample_size = int(input("Enter the sample size (n): "))

z = (sample_mean - population_mean) / (population_std / math.sqrt(sample_size))
p_value = 2 * (1 - norm.cdf(abs(z)))

print(f"
Z-score = {z:.4f}")
print(f"P-value = {p_value:.4f}")

alpha = 0.05
if p_value < alpha:
    print("Result: Reject the null hypothesis (significant difference).")
else:
    print("Result: Fail to reject the null hypothesis (no significant difference).")
