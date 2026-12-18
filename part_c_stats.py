"""Statistical evidence for care ticket resolution times."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _save(frame, name):
    frame.to_csv(ROOT / "outputs" / name, index=False)


def main():
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    all_tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv", keep_default_na=False)
    tickets = all_tickets.loc[all_tickets["resolution_hours"].astype(str).str.strip() != ""].copy()
    tickets["resolution_hours"] = pd.to_numeric(tickets["resolution_hours"])
    values = tickets["resolution_hours"].to_numpy(dtype=float)
    n = len(values)
    mean = float(np.mean(values))
    median = float(np.median(values))
    std_sample = float(np.std(values, ddof=1))
    std_population = float(np.std(values, ddof=0))
    q1, q3 = np.quantile(values, [0.25, 0.75])
    iqr = q3 - q1
    skew = float(tickets["resolution_hours"].skew())
    _save(pd.DataFrame([
        ("n", n), ("mean", mean), ("median", median), ("std_sample", std_sample),
        ("std_population", std_population), ("skew", skew), ("q1", float(q1)), ("q3", float(q3)),
    ], columns=["metric", "value"]), "descriptives.csv")
    outliers = [
        {"method": "IQR", "parameter": k, "count": int(np.sum(values > q3 + k * iqr))}
        for k in (1.0, 1.5, 3.0)
    ]
    outliers.append({"method": "z-score", "parameter": 3, "count": int(np.sum(np.abs((values - mean) / std_population) > 3))})
    _save(pd.DataFrame(outliers), "outliers.csv")

    population_city = tickets["city"].value_counts(normalize=True)
    samples = {
        "srs": tickets.sample(400, random_state=7),
        "stratified": tickets.groupby("city", group_keys=False).sample(frac=400 / len(tickets), random_state=7),
        "convenience": tickets.sort_values(["city", "ticket_id"], kind="stable").head(400),
    }
    sampling_rows = []
    for method, sample in samples.items():
        sample_city = sample["city"].value_counts(normalize=True)
        city_tvd = 0.5 * sum(abs(float(sample_city.get(city, 0)) - float(population_city.get(city, 0)))
                             for city in set(population_city.index) | set(sample_city.index))
        sampling_rows.append({
            "method": method, "n": len(sample),
            "mean_error": abs(float(sample["resolution_hours"].mean()) - mean),
            "city_tvd": city_tvd,
        })
    _save(pd.DataFrame(sampling_rows), "sampling.csv")

    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    (out / "clt.json").write_text(json.dumps({
        "empirical_sd_of_means": float(np.std(means, ddof=1)),
        "theoretical_se": float(std_population / np.sqrt(50)),
        "ratio": float(np.std(means, ddof=1) / (std_population / np.sqrt(50))),
        "skew_of_means": float(pd.Series(means).skew()),
        "skew_of_population": skew,
    }, indent=2), encoding="utf-8")

    t1 = (mean - 24) / (std_sample / np.sqrt(n))
    p1 = float(2 * stats.t.sf(abs(t1), n - 1))
    created = pd.to_datetime(tickets["created_at"])
    weekdays = tickets.loc[created.dt.day_of_week < 5, "resolution_hours"].to_numpy(dtype=float)
    weekends = tickets.loc[created.dt.day_of_week >= 5, "resolution_hours"].to_numpy(dtype=float)
    t2 = (weekdays.mean() - weekends.mean()) / np.sqrt(
        weekdays.var(ddof=1) / len(weekdays) + weekends.var(ddof=1) / len(weekends)
    )
    df2 = len(weekdays) + len(weekends) - 2
    p2 = float(2 * stats.t.sf(abs(t2), df2))
    agents = pd.read_csv(ROOT / "data" / "agents.csv")
    differences = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    t3 = float(differences.mean() / (differences.std(ddof=1) / np.sqrt(len(differences))))
    p3 = float(2 * stats.t.sf(abs(t3), len(differences) - 1))
    metro_groups = [tickets.loc[tickets.city == city, "resolution_hours"].to_numpy(dtype=float) for city in METRO]
    f4, p4 = stats.f_oneway(*metro_groups)
    metro_tickets = tickets.loc[tickets.city.isin(METRO)]
    contingency = pd.crosstab(metro_tickets["city"], metro_tickets["channel"]).reindex(METRO)
    chi5, p5, _, _ = stats.chi2_contingency(contingency, correction=False)
    tests = [
        ("T1", "One-sample mean resolution against 24 hours", t1, n - 1, p1),
        ("T2", "Weekday versus weekend mean resolution", float(t2), df2, p2),
        ("T3", "Paired agent hours before minus after", t3, len(differences) - 1, p3),
        ("T4", "One-way ANOVA across four metro cities", float(f4), 3, float(p4)),
        ("T5", "Chi-square independence of metro city and channel", float(chi5), 6, float(p5)),
    ]
    _save(pd.DataFrame([
        {"test_id": ident, "description": desc, "statistic": statistic, "df": df,
         "p_value": pvalue, "decision": "reject_H0" if pvalue < 0.05 else "fail_to_reject_H0"}
        for ident, desc, statistic, df, pvalue in tests
    ]), "hypothesis_tests.csv")

    ci_rows = []
    for city, group in tickets.loc[tickets.city.isin(METRO)].groupby("city"):
        vals = group["resolution_hours"].to_numpy(dtype=float)
        avg, sd, count = vals.mean(), vals.std(ddof=1), len(vals)
        margin = stats.t.ppf(0.975, count - 1) * sd / np.sqrt(count)
        ci_rows.append({"city": city, "n": count, "mean": avg, "ci_low": avg - margin, "ci_high": avg + margin})
    _save(pd.DataFrame(ci_rows).sort_values("city"), "confidence_intervals.csv")

    error_rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        shifted = values - values.mean() + true_mean
        sim_rng = np.random.default_rng(11)
        critical = stats.t.ppf(0.975, df=sample_size - 1)
        rejected = 0
        for _ in range(2000):
            sample = sim_rng.choice(shifted, size=sample_size, replace=True)
            t_stat = (sample.mean() - 24) / (sample.std(ddof=1) / np.sqrt(sample_size))
            rejected += abs(t_stat) > critical
        error_rows.append({"true_mean": true_mean, "sample_size": sample_size,
                           "rejection_rate": rejected / 2000})
    _save(pd.DataFrame(error_rows), "error_rates.csv")


if __name__ == "__main__":
    main()
