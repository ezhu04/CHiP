import math
from scipy.stats import t

def mean_and_ci(x1, x2, x3):
    data = [x1, x2, x3]
    n = 3
    
    mean = sum(data) / n
    s = math.sqrt(sum((x - mean)**2 for x in data) / (n - 1))
    se = s / math.sqrt(n)
    
    # 95% CI uses t distribution with df = n - 1 = 2
    t_value = t.ppf(0.975, df=n-1)
    
    margin = t_value * se
    lower = mean - margin
    upper = mean + margin
    
    return mean, (lower, upper)

if __name__ == "__main__":
    # ChnSentiCorp results
    results = {
        "BPE Pinyin (Tonal)": [68, 68.25, 68.33],
        "HC Pinyin (Tonal)": [60.08, 60.58, 60.08],
        "BPE Pinyin (Non-Tonal)": [81.50, 82, 81.25],
        "HC Pinyin (Non-Tonal)": [82.25, 83.42, 81.75],
        "ChineseBERT": [95.83, 95.75, 94.83]
    }

    print(f"{'Method':25}  Mean (Accuracy %)    95% CI Margin")
    print("-" * 65)
    
    for method, vals in results.items():
        mean, (lower, upper) = mean_and_ci(*vals)
        margin = upper - mean
        print(f"{method:35}  {mean:6.2f} ± {margin:5.2f}")