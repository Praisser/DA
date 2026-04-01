"""
Program 4
Question: Implement one-sample and two-sample t-tests in Python and interpret the results.
"""

import numpy as np
from scipy import stats


def one_sample_t_test(sample_data, population_mean, alpha=0.05):
    print("--- One-Sample T-Test ---")
    print(f"Sample Data: {sample_data}")
    print(f"Hypothesized Population Mean: {population_mean}")

    t_statistic, p_value = stats.ttest_1samp(sample_data, population_mean)

    print(f"T-statistic: {t_statistic:.4f}")
    print(f"P-value: {p_value:.4f}")

    if p_value < alpha:
        print("Conclusion: Reject the null hypothesis.")
    else:
        print("Conclusion: Fail to reject the null hypothesis.")
    print("-" * 30)


def two_sample_t_test(sample1_data, sample2_data, alpha=0.05, equal_variances=True):
    print("--- Two-Sample Independent T-Test ---")
    print(f"Sample 1 Data: {sample1_data}")
    print(f"Sample 2 Data: {sample2_data}")

    t_statistic, p_value = stats.ttest_ind(sample1_data, sample2_data, equal_var=equal_variances)

    print(f"T-statistic: {t_statistic:.4f}")
    print(f"P-value: {p_value:.4f}")

    if p_value < alpha:
        print("Conclusion: Reject the null hypothesis.")
    else:
        print("Conclusion: Fail to reject the null hypothesis.")
    print("-" * 30)


if __name__ == "__main__":
    student_heights = np.array([175, 168, 172, 180, 165, 170, 178, 169, 173, 176])
    one_sample_t_test(student_heights, 170)

    scores_method_a = np.array([85, 90, 78, 92, 88, 76, 89, 95, 80, 87])
    scores_method_b = np.array([75, 82, 70, 88, 79, 68, 80, 85, 72, 77])
    two_sample_t_test(scores_method_a, scores_method_b, equal_variances=True)
