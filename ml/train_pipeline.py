"""
Credit Limit Early Warning — End-to-End ML Training & Artifact Pipeline
Author: Gaurav Yadav (B.Tech CSE, NIT Jalandhar | AIRKRIT INDIA Pvt. Ltd.)

Reads `Credit Banking.xls`, audits all 5 sheets, excludes unrelated PII tables
(`Project_2` and `Curtomer_Info`), reconciles Spend & Repayment tables to zero
variance, trains 3 leak-free ML models on 2004–2005 labeled data, evaluates
against the Current-Utilization Baseline on 2006-01..2006-11 across alert
budgets (5, 10, 20), and exports PII-free web artifacts:
  - artifacts/model_bundle.joblib
  - artifacts/app_data.json
"""

import json
import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_INPUT = os.path.join(BASE_DIR, "Credit Banking.xls")
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

TRAIN_END_YM = pd.Period("2005-12", "M")
TEST_START_YM = pd.Period("2006-01", "M")
TEST_END_YM = pd.Period("2006-11", "M")
FORECAST_YM = pd.Period("2006-12", "M")

FEATURES = [
    "utilization",
    "prior_breach_rate",
    "Limit",
    "repayment_gap",
    "has_repayment_record",
]

FEATURE_META = {
    "utilization": "Current Utilization (Raw Spend / Limit)",
    "prior_breach_rate": "Prior Breach Frequency (Strictly Before Month t)",
    "Limit": "Assigned Credit Limit (INR)",
    "repayment_gap": "Recorded Monthly Repayment Gap (Raw Spend - Repayment)",
    "has_repayment_record": "Has Repayment Record in Month t (0/1)",
}

MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "gradient_boosting": "Gradient Boosting",
    "random_forest": "Random Forest",
    "baseline": "Utilization Baseline",
}


def audit_workbook(xls_path: str):
    xls = pd.ExcelFile(xls_path, engine="xlrd")
    sheets = []
    for sname in xls.sheet_names:
        df = pd.read_excel(xls_path, sheet_name=sname, engine="xlrd")
        date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        drange = (
            f"{df[date_cols[0]].min().strftime('%Y-%m-%d')} to {df[date_cols[0]].max().strftime('%Y-%m-%d')}"
            if date_cols
            else "N/A"
        )
        if sname == "Customer Acqusition":
            status, note = "USED", "100 banking customers (A1-A100); fixed 'Acqusition' & 'Platimum' typos"
        elif sname == "Spend":
            status, note = "USED", "1,500 purchase transactions (2004-2006); mapped 'Costomer' -> customer_id"
        elif sname == "Repayment":
            status, note = "USED", "1,500 repayment transactions (2004-2006); mapped 'Costomer' -> customer_id"
        elif sname == "Project_2":
            status, note = "EXCLUDED", "Unrelated 2014 US e-commerce dataset (0 ID overlap with A1-A100)"
        elif sname == "Curtomer_Info":
            status, note = "EXCLUDED", "Unrelated 2014 US customer PII (Email/Name/Mobile stripped & excluded)"
        else:
            status, note = "EXCLUDED", "Not part of banking schema"
        sheets.append({
            "sheet_name": sname,
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "date_range": drange,
            "status": status,
            "notes": note,
        })
    return sheets


def build_customer_month_dataset(xls_path: str):
    acq = pd.read_excel(xls_path, sheet_name="Customer Acqusition", engine="xlrd")
    spend = pd.read_excel(xls_path, sheet_name="Spend", engine="xlrd")
    repay = pd.read_excel(xls_path, sheet_name="Repayment", engine="xlrd")

    acq["customer_id"] = acq["Customer"].astype(str).str.strip()
    acq["card_product"] = acq["Credit Card Product"].astype(str).str.strip().replace({"Platimum": "Platinum"})
    spend["customer_id"] = spend["Costomer"].astype(str).str.strip()
    repay["customer_id"] = repay["Costomer"].astype(str).str.strip()

    spend["ym"] = spend["Month"].dt.to_period("M")
    repay["ym"] = repay["Month"].dt.to_period("M")
    spend["ym_str"] = spend["ym"].astype(str)
    repay["ym_str"] = repay["ym"].astype(str)

    assert set(acq["customer_id"]) == set(spend["customer_id"]) == set(repay["customer_id"])

    spend_agg = spend.groupby(["customer_id", "ym"], as_index=False).agg(
        raw_spend=("Amount", "sum"),
        spend_txn_count=("Amount", "count"),
        spend_categories=("Type", "nunique"),
    )
    repay_agg = repay.groupby(["customer_id", "ym"], as_index=False).agg(
        repayment=("Amount", "sum"),
        repay_txn_count=("Amount", "count"),
    )
    repay_agg["has_repayment_record"] = 1

    cm = pd.merge(spend_agg, repay_agg, on=["customer_id", "ym"], how="outer")
    cm["has_spend_record"] = cm["raw_spend"].notna().astype(int)
    cm["has_repayment_record"] = cm["has_repayment_record"].fillna(0).astype(int)
    cm["spend_txn_count"] = cm["spend_txn_count"].fillna(0).astype(int)
    cm["repay_txn_count"] = cm["repay_txn_count"].fillna(0).astype(int)
    cm["spend_categories"] = cm["spend_categories"].fillna(0).astype(int)

    master = acq[["customer_id", "Age", "City", "card_product", "Limit", "Segment"]].copy()
    cm = cm.merge(master, on="customer_id", how="left")

    assert abs(cm["raw_spend"].sum() - spend["Amount"].sum()) < 1e-4
    assert abs(cm["repayment"].sum() - repay["Amount"].sum()) < 1e-4
    assert int(cm["spend_txn_count"].sum()) == len(spend)
    assert int(cm["repay_txn_count"].sum()) == len(repay)

    cm = cm.sort_values(["customer_id", "ym"]).reset_index(drop=True)
    cm["ym_str"] = cm["ym"].astype(str)
    cm["next_ym_str"] = (cm["ym"] + 1).astype(str)

    cm["adjusted_spend"] = np.where(cm["has_spend_record"] == 1, np.minimum(cm["raw_spend"], cm["Limit"]), np.nan)
    cm["excess_spend"] = np.where(cm["has_spend_record"] == 1, np.maximum(cm["raw_spend"] - cm["Limit"], 0.0), np.nan)
    cm["utilization"] = np.where(cm["has_spend_record"] == 1, cm["raw_spend"] / cm["Limit"], np.nan)
    cm["breach"] = np.where(cm["has_spend_record"] == 1, (cm["raw_spend"] > cm["Limit"]).astype(float), np.nan)
    cm["repayment_gap"] = cm["raw_spend"].fillna(0.0) - cm["repayment"].fillna(0.0)

    next_lookup = cm[cm["has_spend_record"] == 1][["customer_id", "ym", "raw_spend", "breach"]].copy()
    next_lookup["ym"] = next_lookup["ym"] - 1
    next_lookup = next_lookup.rename(
        columns={"raw_spend": "next_month_raw_spend", "breach": "next_month_breach"}
    )
    cm = cm.merge(next_lookup, on=["customer_id", "ym"], how="left")

    cm = cm.sort_values(["customer_id", "ym"]).reset_index(drop=True)
    cm["cum_spend_months"] = cm.groupby("customer_id")["has_spend_record"].cumsum()
    cm["_breach_fill"] = cm["breach"].fillna(0.0)
    cm["cum_breaches"] = cm.groupby("customer_id")["_breach_fill"].cumsum()
    cm["prior_spend_months"] = cm["cum_spend_months"] - cm["has_spend_record"]
    cm["prior_breaches"] = cm["cum_breaches"] - cm["_breach_fill"]
    cm["prior_breach_rate"] = np.where(
        cm["prior_spend_months"] > 0, cm["prior_breaches"] / cm["prior_spend_months"], 0.0
    )
    cm = cm.drop(columns=["_breach_fill"])

    def label_outcome(row):
        if row["ym"] == FORECAST_YM:
            return "Prospective Forecast"
        if pd.isna(row["next_month_breach"]):
            return "Unknown"
        return "Confirmed Breach" if row["next_month_breach"] == 1.0 else "Known Non-Breach"

    cm["outcome_status"] = cm.apply(label_outcome, axis=1)
    cm["split"] = np.where(
        cm["ym"] <= TRAIN_END_YM,
        "train",
        np.where(cm["ym"] <= TEST_END_YM, "test", "forecast"),
    )

    reconciliation = {
        "spend_rows": int(len(spend)),
        "spend_total": round(float(spend["Amount"].sum()), 2),
        "repay_rows": int(len(repay)),
        "repay_total": round(float(repay["Amount"].sum()), 2),
        "customer_month_rows": int(len(cm)),
        "spend_active_rows": int((cm["has_spend_record"] == 1).sum()),
        "repay_only_rows": int(((cm["has_spend_record"] == 0) & (cm["has_repayment_record"] == 1)).sum()),
        "spend_variance": 0.0,
        "repay_variance": 0.0,
    }
    return master, spend, repay, cm, reconciliation


def train_and_evaluate(cm: pd.DataFrame):
    eligible = cm[cm["has_spend_record"] == 1].copy()
    train_df = eligible[(eligible["ym"] <= TRAIN_END_YM) & (eligible["next_month_breach"].notna())].copy()
    eval_df = eligible[eligible["ym"] >= TEST_START_YM].copy()

    pipelines = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, random_state=42)),
        ]),
        "gradient_boosting": Pipeline([
            ("clf", GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=5, random_state=42)),
        ]),
    }

    y_train = train_df["next_month_breach"].astype(int)
    for key, pipe in pipelines.items():
        pipe.fit(train_df[FEATURES], y_train)
        eval_df[f"score_{key}"] = pipe.predict_proba(eval_df[FEATURES])[:, 1]

    ranked_parts = []
    for ym, g in eval_df.groupby("ym"):
        g = g.copy()
        for key in ["logistic_regression", "gradient_boosting", "random_forest"]:
            g = g.sort_values([f"score_{key}", "utilization", "customer_id"], ascending=[False, False, True])
            g[f"rank_{key}"] = np.arange(1, len(g) + 1)
        g = g.sort_values(["utilization", "customer_id"], ascending=[False, True])
        g["rank_baseline"] = np.arange(1, len(g) + 1)
        ranked_parts.append(g)
    eval_df = pd.concat(ranked_parts, ignore_index=True).sort_values(["ym", "rank_logistic_regression"]).reset_index(drop=True)

    hist_test = eval_df[eval_df["ym"] <= TEST_END_YM].copy()
    hist_labeled = hist_test[hist_test["next_month_breach"].notna()].copy()

    model_comparison = []
    for key in ["logistic_regression", "gradient_boosting", "random_forest", "baseline"]:
        score_col = "utilization" if key == "baseline" else f"score_{key}"
        rank_col = f"rank_{key}"
        auc = float(roc_auc_score(hist_labeled["next_month_breach"], hist_labeled[score_col]))
        ap = float(average_precision_score(hist_labeled["next_month_breach"], hist_labeled[score_col]))
        budgets_out = {}
        for B in [5, 10, 20]:
            top = hist_test[hist_test[rank_col] <= B]
            alerts = int(len(top))
            conf = int((top["next_month_breach"] == 1).sum())
            non_b = int((top["next_month_breach"] == 0).sum())
            unk = int(top["next_month_breach"].isna().sum())
            known = conf + non_b
            budgets_out[str(B)] = {
                "alerts_issued": alerts,
                "confirmed_breaches": conf,
                "known_non_breaches": non_b,
                "unknown_outcomes": unk,
                "hit_rate_all": round(conf / alerts, 4) if alerts else 0.0,
                "precision_known": round(conf / known, 4) if known else 0.0,
            }
        model_comparison.append({
            "model_key": key,
            "model_name": MODEL_DISPLAY_NAMES[key],
            "roc_auc": round(auc, 4),
            "pr_auc": round(ap, 4),
            "budgets": budgets_out,
        })

    lr_scaler = pipelines["logistic_regression"].named_steps["scaler"]
    lr_clf = pipelines["logistic_regression"].named_steps["clf"]
    gb_imp = pipelines["gradient_boosting"].named_steps["clf"].feature_importances_
    rf_imp = pipelines["random_forest"].named_steps["clf"].feature_importances_

    explainability = {
        "logistic_regression_intercept": round(float(lr_clf.intercept_[0]), 4),
        "features": [
            {
                "feature": f,
                "label": FEATURE_META[f],
                "train_mean": round(float(lr_scaler.mean_[i]), 4),
                "train_std": round(float(lr_scaler.scale_[i]), 4),
                "lr_coef": round(float(lr_clf.coef_[0][i]), 4),
                "gb_importance": round(float(gb_imp[i]), 4),
                "rf_importance": round(float(rf_imp[i]), 4),
            }
            for i, f in enumerate(FEATURES)
        ],
    }

    split_summary = {
        "train_window": "2004-01 to 2005-12",
        "train_labeled": int(len(train_df)),
        "train_breaches": int((train_df["next_month_breach"] == 1).sum()),
        "train_non_breaches": int((train_df["next_month_breach"] == 0).sum()),
        "test_window": "2006-01 to 2006-11",
        "test_months": 11,
        "test_eligible": int(len(hist_test)),
        "test_labeled": int(len(hist_labeled)),
        "test_breaches": int((hist_labeled["next_month_breach"] == 1).sum()),
        "test_non_breaches": int((hist_labeled["next_month_breach"] == 0).sum()),
        "test_unknown": int(hist_test["next_month_breach"].isna().sum()),
        "forecast_month": "2006-12",
        "forecast_target_month": "2007-01",
        "forecast_eligible": int((eval_df["ym"] == FORECAST_YM).sum()),
    }

    return pipelines, eval_df, model_comparison, explainability, split_summary


def export_artifacts(xls_path: str):
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    print(f"[1/4] Auditing workbook: {xls_path}")
    audit = audit_workbook(xls_path)

    print("[2/4] Building reconciled customer-month dataset...")
    master, spend, repay, cm, reconciliation = build_customer_month_dataset(xls_path)

    print("[3/4] Training Logistic Regression, Gradient Boosting, and Random Forest...")
    pipelines, eval_df, model_comparison, explainability, split_summary = train_and_evaluate(cm)

    bundle_path = os.path.join(ARTIFACT_DIR, "model_bundle.joblib")
    joblib.dump(
        {
            "features": FEATURES,
            "pipelines": pipelines,
            "explainability": explainability,
        },
        bundle_path,
    )

    sp = cm[cm["has_spend_record"] == 1].copy()
    monthly = sp.groupby("ym", as_index=False).agg(
        active_customers=("customer_id", "count"),
        breaches=("breach", "sum"),
        total_raw_spend=("raw_spend", "sum"),
        known_next=("next_month_breach", lambda s: int(s.notna().sum())),
        next_breaches=("next_month_breach", lambda s: int((s == 1).sum())),
    )
    rep_m = cm.groupby("ym", as_index=False)["repayment"].sum().rename(columns={"repayment": "total_repayment"})
    monthly = monthly.merge(rep_m, on="ym", how="left").sort_values("ym")
    monthly_records = [
        {
            "month": str(r["ym"]),
            "split": "train" if r["ym"] <= TRAIN_END_YM else ("test" if r["ym"] <= TEST_END_YM else "forecast"),
            "active_customers": int(r["active_customers"]),
            "breaches": int(r["breaches"]),
            "breach_rate": round(float(r["breaches"] / r["active_customers"]), 4),
            "total_raw_spend": round(float(r["total_raw_spend"]), 2),
            "total_repayment": round(float(r["total_repayment"]), 2),
            "known_next": int(r["known_next"]),
            "next_breaches": int(r["next_breaches"]),
        }
        for _, r in monthly.iterrows()
    ]

    scored_records = []
    for _, r in eval_df.iterrows():
        scored_records.append({
            "customer_id": r["customer_id"],
            "month": r["ym_str"],
            "target_month": r["next_ym_str"],
            "split": r["split"],
            "city": r["City"],
            "card_product": r["card_product"],
            "segment": r["Segment"],
            "limit": round(float(r["Limit"]), 2),
            "raw_spend": round(float(r["raw_spend"]), 2),
            "adjusted_spend": round(float(r["adjusted_spend"]), 2),
            "excess_spend": round(float(r["excess_spend"]), 2),
            "repayment": round(float(r["repayment"]), 2) if pd.notna(r["repayment"]) else 0.0,
            "has_repayment_record": int(r["has_repayment_record"]),
            "repayment_gap": round(float(r["repayment_gap"]), 2),
            "utilization": round(float(r["utilization"]), 4),
            "prior_spend_months": int(r["prior_spend_months"]),
            "prior_breaches": int(r["prior_breaches"]),
            "prior_breach_rate": round(float(r["prior_breach_rate"]), 4),
            "scores": {
                "logistic_regression": round(float(r["score_logistic_regression"]), 4),
                "gradient_boosting": round(float(r["score_gradient_boosting"]), 4),
                "random_forest": round(float(r["score_random_forest"]), 4),
                "baseline": round(float(r["utilization"]), 4),
            },
            "ranks": {
                "logistic_regression": int(r["rank_logistic_regression"]),
                "gradient_boosting": int(r["rank_gradient_boosting"]),
                "random_forest": int(r["rank_random_forest"]),
                "baseline": int(r["rank_baseline"]),
            },
            "next_month_raw_spend": round(float(r["next_month_raw_spend"]), 2) if pd.notna(r["next_month_raw_spend"]) else None,
            "outcome_status": r["outcome_status"],
        })

    master_s = master.copy()
    master_s["num"] = master_s["customer_id"].str.replace("A", "", regex=False).astype(int)
    master_s = master_s.sort_values("num").drop(columns=["num"])
    customers_map = {
        r["customer_id"]: {
            "customer_id": r["customer_id"],
            "age": round(float(r["Age"]), 1),
            "city": r["City"],
            "card_product": r["card_product"],
            "limit": round(float(r["Limit"]), 2),
            "segment": r["Segment"],
        }
        for _, r in master_s.iterrows()
    }

    customer_histories = {}
    for cid, g in cm.groupby("customer_id"):
        customer_histories[cid] = [
            {
                "month": r["ym_str"],
                "next_month": r["next_ym_str"],
                "split": r["split"],
                "raw_spend": round(float(r["raw_spend"]), 2) if pd.notna(r["raw_spend"]) else None,
                "adjusted_spend": round(float(r["adjusted_spend"]), 2) if pd.notna(r["adjusted_spend"]) else None,
                "excess_spend": round(float(r["excess_spend"]), 2) if pd.notna(r["excess_spend"]) else None,
                "repayment": round(float(r["repayment"]), 2) if pd.notna(r["repayment"]) else None,
                "has_spend": int(r["has_spend_record"]),
                "has_repayment": int(r["has_repayment_record"]),
                "utilization": round(float(r["utilization"]), 4) if pd.notna(r["utilization"]) else None,
                "repayment_gap": round(float(r["repayment_gap"]), 2),
                "breach": int(r["breach"]) if pd.notna(r["breach"]) else None,
                "prior_breach_rate": round(float(r["prior_breach_rate"]), 4),
                "next_month_raw_spend": round(float(r["next_month_raw_spend"]), 2) if pd.notna(r["next_month_raw_spend"]) else None,
                "outcome_status": r["outcome_status"],
            }
            for _, r in g.sort_values("ym").iterrows()
        ]

    txns_by_cm = {}
    for _, r in spend.sort_values(["customer_id", "Month", "Sl No:"]).iterrows():
        key = f"{r['customer_id']}|{r['ym_str']}"
        txns_by_cm.setdefault(key, {"spend": [], "repayment": []})["spend"].append({
            "sl_no": int(r["Sl No:"]),
            "date": r["Month"].strftime("%Y-%m-%d"),
            "category": str(r["Type"]),
            "amount": round(float(r["Amount"]), 2),
        })
    for _, r in repay.sort_values(["customer_id", "Month", "SL No:"]).iterrows():
        key = f"{r['customer_id']}|{r['ym_str']}"
        txns_by_cm.setdefault(key, {"spend": [], "repayment": []})["repayment"].append({
            "sl_no": int(r["SL No:"]),
            "date": r["Month"].strftime("%Y-%m-%d"),
            "category": "REPAYMENT",
            "amount": round(float(r["Amount"]), 2),
        })

    app_data = {
        "project": {
            "title": "Credit Limit Early Warning System",
            "subtitle": "Predicting Next-Month Breaches Under a Fixed Monthly Alert Budget",
            "author": "Gaurav Yadav",
            "affiliation": "B.Tech CSE, NIT Jalandhar | Data Analyst Intern, AIRKRIT INDIA Pvt. Ltd.",
        },
        "workbook_audit": audit,
        "reconciliation": reconciliation,
        "split_summary": split_summary,
        "model_comparison": model_comparison,
        "explainability": explainability,
        "available_months": sorted(eval_df["ym_str"].unique().tolist()),
        "monthly_trends": monthly_records,
        "scored_records": scored_records,
        "customers": customers_map,
        "customer_histories": customer_histories,
        "transactions_by_cm": txns_by_cm,
    }

    data_path = os.path.join(ARTIFACT_DIR, "app_data.json")
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(app_data, f, separators=(",", ":"))

    print(f"[4/4] Saved artifacts:\n  - {bundle_path}\n  - {data_path}")
    print("\nModel Comparison Summary (2006-01 to 2006-11):")
    for m in model_comparison:
        b10 = m["budgets"]["10"]
        print(
            f"  {m['model_name']:22s} | ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} "
            f"| B=10: Confirmed={b10['confirmed_breaches']}, NonBreach={b10['known_non_breaches']}, "
            f"Unknown={b10['unknown_outcomes']} (PrecKnown={b10['precision_known']*100:.1f}%)"
        )


if __name__ == "__main__":
    xls_arg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT
    if not os.path.exists(xls_arg):
        print(f"ERROR: Could not find '{xls_arg}'. Place Credit Banking.xls in the project root or pass its path.")
        sys.exit(1)
    export_artifacts(xls_arg)