"""Reconcile SQL with pandas and DuckDB.
SQLite rounds half away from zero while pandas uses round-to-even; the stated tolerance
absorbs exact half-cent differences such as S1861 in q08."""
from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TOL = 0.01 + 1e-9


def _match(sql_frame, other_frame, keys):
    if len(sql_frame) != len(other_frame):
        return False
    left = sql_frame.reset_index(drop=True)
    right = other_frame.reset_index(drop=True)
    if list(left.columns) != list(right.columns):
        right = right[left.columns]
    for column in left.columns:
        if column in keys:
            if not left[column].astype(str).equals(right[column].astype(str)):
                return False
        else:
            a = pd.to_numeric(left[column], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(right[column], errors="coerce").to_numpy(dtype=float)
            if not np.all((np.isnan(a) & np.isnan(b)) | np.isclose(a, b, atol=TOL, rtol=0)):
                return False
    return True


def pandas_q02(plans, subs):
    joined = subs.merge(plans[["plan_id"]], on="plan_id", how="inner")
    result = joined.groupby("plan_id", as_index=False).agg(
        subscribers=("subscriber_id", "count"), avg_charges_inr=("monthly_charges_inr", "mean"),
        churners=("churned", "sum"),
    )
    result["churn_rate_pct"] = 100.0 * result["churners"] / result["subscribers"]
    return result.drop(columns="churners").sort_values("plan_id").reset_index(drop=True)


def pandas_q03(plans, subs):
    return (plans[["plan_id", "plan_name"]].merge(
        subs.groupby("plan_id").size().rename("subscribers"), on="plan_id", how="left"
    ).fillna({"subscribers": 0}).assign(subscribers=lambda d: d["subscribers"].astype(int))
            .sort_values("plan_id").reset_index(drop=True))


def pandas_q05(tickets):
    billing = set(tickets.loc[tickets.category == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets.category == "router", "subscriber_id"])
    counts = {
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router), "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }
    return pd.DataFrame([counts])


def pandas_q07(subs):
    result = subs[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    result["row_num"] = result.groupby("city")["monthly_charges_inr"].rank(
        method="first", ascending=False
    ).astype(int)
    # Break row-number ties by subscriber_id exactly as SQL does.
    result = result.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                                ascending=[True, False, True], kind="stable")
    result["row_num"] = result.groupby("city").cumcount() + 1
    result["rnk"] = result.groupby("city")["monthly_charges_inr"].rank(
        method="min", ascending=False
    ).astype(int)
    result["dense_rnk"] = result.groupby("city")["monthly_charges_inr"].rank(
        method="dense", ascending=False
    ).astype(int)
    result["city_avg_charges_inr"] = result.groupby("city")["monthly_charges_inr"].transform("mean")
    return result.loc[result.row_num <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)


def pandas_q08(usage):
    monthly = usage.sort_values(["subscriber_id", "month"], kind="stable").copy()
    groups = monthly.groupby("subscriber_id", sort=False)
    monthly["usage_sep_gb"] = groups["data_gb"].shift(1)
    monthly["usage_3m_avg_gb"] = groups["data_gb"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    result = monthly.loc[monthly.month == "2026-10", [
        "subscriber_id", "data_gb", "usage_sep_gb", "usage_3m_avg_gb"
    ]].copy()
    result["usage_change_pct"] = (
        100 * (result["data_gb"] - result["usage_sep_gb"]) / result["usage_sep_gb"]
    ).round(2)
    result["usage_3m_avg_gb"] = result["usage_3m_avg_gb"].round(2)
    result = result.rename(columns={"data_gb": "usage_oct_gb"})
    return result[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]].reset_index(drop=True)


def main():
    out = ROOT / "outputs"
    pd.read_csv(out / "sql_q09_features.csv").to_csv(out / "subscriber_features.csv", index=False)
    with sqlite3.connect(ROOT / "data" / "care.db") as con:
        plans = pd.read_sql_query("SELECT * FROM plans ORDER BY plan_id", con)
        subs = pd.read_sql_query("SELECT * FROM subscribers ORDER BY subscriber_id", con)
        tickets = pd.read_sql_query("SELECT * FROM tickets ORDER BY ticket_id", con)
        usage = pd.read_sql_query("SELECT * FROM monthly_usage ORDER BY subscriber_id, month", con)
        sql_frames = {name: pd.read_csv(out / f"sql_{name}.csv") for name in
                      ("q02_plan_summary", "q03_plan_leftjoin", "q05_set_operations",
                       "q07_top_per_city", "q08_usage_trend")}
        ref_q02 = pandas_q02(plans, subs)
        ref_q03 = pandas_q03(plans, subs)
        ref_q05 = pandas_q05(tickets)
        ref_q07 = pandas_q07(subs)
        ref_q08 = pandas_q08(usage)
        refs = {
            "q02_plan_summary": (ref_q02, ["plan_id"]),
            "q03_plan_leftjoin": (ref_q03, ["plan_id"]),
            "q05_set_operations": (ref_q05, []),
            "q07_top_per_city": (ref_q07, ["city", "subscriber_id"]),
            "q08_usage_trend": (ref_q08, ["subscriber_id"]),
        }
        comparisons = []
        for query, (other, keys) in refs.items():
            sql = sql_frames[query]
            comparisons.append({"query": query, "engine": "pandas", "rows_sql": len(sql),
                                "rows_other": len(other), "match": _match(sql, other, keys)})

        # DuckDB independently computes q07 from the source DataFrame.
        started = time.perf_counter()
        duckdb.register("subscriber_frame", subs)
        duck_q07 = duckdb.sql("""
            WITH ranked AS (
              SELECT city, subscriber_id, monthly_charges_inr,
                ROW_NUMBER() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) row_num,
                RANK() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC) rnk,
                DENSE_RANK() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC) dense_rnk,
                AVG(monthly_charges_inr) OVER(PARTITION BY city) city_avg_charges_inr
              FROM subscriber_frame)
            SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
            FROM ranked WHERE row_num <= 3 ORDER BY city, row_num
        """).df()
        duck_q07_seconds = time.perf_counter() - started
        comparisons.append({"query": "q07_top_per_city", "engine": "duckdb",
                            "rows_sql": len(sql_frames["q07_top_per_city"]),
                            "rows_other": len(duck_q07),
                            "match": _match(sql_frames["q07_top_per_city"], duck_q07,
                                            ["city", "subscriber_id"])})

        query_text = (ROOT / "queries.sql").read_text(encoding="utf-8")
        query_map = dict(zip(re.findall(r"(?m)^-- name: (\w+)\s*$", query_text),
                             re.split(r"(?m)^-- name: \w+\s*$", query_text)[1:]))
        q01_unpaged = re.sub(r"(?is)\s+LIMIT\s+10\s+OFFSET\s+5\s*;?\s*$", "", query_map["q01_filter"])
        count = pd.read_sql_query(f"SELECT COUNT(*) AS n FROM ({q01_unpaged})", con).iloc[0, 0]
        (out / "q01_unpaged_rows.txt").write_text(f"{count}\n", encoding="utf-8")

        # Informational timing for both query families across the three engines.
        times = []
        for query, sql_name in [("q07", "q07_top_per_city"), ("q08", "q08_usage_trend")]:
            started = time.perf_counter()
            pd.read_sql_query(query_map[sql_name], con)
            times.append({"engine": "sqlite", "query": query, "seconds": time.perf_counter() - started})
        for query, operation in [("q07", lambda: pandas_q07(subs)), ("q08", lambda: pandas_q08(usage))]:
            started = time.perf_counter()
            operation()
            times.append({"engine": "pandas", "query": query, "seconds": time.perf_counter() - started})
        started = time.perf_counter()
        duckdb.register("usage_frame", usage)
        duckdb.sql("""
            WITH x AS (SELECT subscriber_id,month,data_gb,
              LAG(data_gb) OVER(PARTITION BY subscriber_id ORDER BY month) prev,
              AVG(data_gb) OVER(PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) avg3
              FROM usage_frame)
            SELECT subscriber_id, data_gb, prev, ROUND(100*(data_gb-prev)/prev,2), ROUND(avg3,2)
            FROM x WHERE month='2026-10'
        """).df()
        duck_q08_seconds = time.perf_counter() - started
        times.extend([
            {"engine": "duckdb", "query": "q07", "seconds": duck_q07_seconds},
            {"engine": "duckdb", "query": "q08", "seconds": duck_q08_seconds},
        ])
    pd.DataFrame(comparisons, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        out / "sql_pandas_reconciliation.csv", index=False
    )
    pd.DataFrame(times, columns=["engine", "query", "seconds"]).to_csv(out / "engine_comparison.csv", index=False)


if __name__ == "__main__":
    main()
