"""
elder_fraud_protection.py
=========================
Elder Financial Fraud Protection Toolkit
Part of the Fraud Detection Toolkit.

Detects patterns associated with financial exploitation of older adults —
a documented and growing category of U.S. financial fraud. Combines
rule-based behavioral red flags (sudden large withdrawals, new payees,
unusual account activity, isolation indicators) with unsupervised anomaly
scoring to surface accounts that may warrant a wellness check or review.

This is a research / demonstration tool. It is trained and demonstrated on
SYNTHETIC data generated within this script. It is not a production system
and should not be used as the sole basis for any decision affecting a real
individual.

Author: Nur Mohammad
License: MIT
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Dict

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    _SKLEARN = True
except ImportError:
    _SKLEARN = False


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
@dataclass
class ElderFraudConfig:
    """Thresholds for elder-financial-exploitation red flags."""
    large_withdrawal_multiplier: float = 5.0   # vs. account's normal activity
    new_payee_large_amount: float = 2000.0     # first payment to a new payee
    account_change_window_days: int = 30       # recent contact/beneficiary change
    spike_multiplier: float = 4.0              # activity spike vs. baseline


# ----------------------------------------------------------------------
# Rule-based behavioral red flags
# ----------------------------------------------------------------------
class RuleBasedElderFraud:
    """Deterministic red flags associated with elder financial exploitation."""

    def __init__(self, config: ElderFraudConfig = None):
        self.config = config or ElderFraudConfig()

    def flag_account(self, acct: Dict) -> List[str]:
        flags = []
        c = self.config

        # 1. Sudden large withdrawal relative to the account's normal behavior
        baseline = max(acct.get("avg_monthly_withdrawal", 0.0), 1.0)
        if acct.get("recent_withdrawal", 0.0) >= c.large_withdrawal_multiplier * baseline:
            flags.append("sudden_large_withdrawal")

        # 2. Large payment to a newly added payee
        if (acct.get("new_payee", False)
                and acct.get("new_payee_amount", 0.0) >= c.new_payee_large_amount):
            flags.append("large_payment_to_new_payee")

        # 3. Recent change to contact info or beneficiary (common in scams)
        if acct.get("days_since_account_change", 999) <= c.account_change_window_days:
            flags.append("recent_account_detail_change")

        # 4. Sudden spike in transaction activity
        base_activity = max(acct.get("baseline_monthly_txns", 0.0), 1.0)
        if acct.get("recent_monthly_txns", 0.0) >= c.spike_multiplier * base_activity:
            flags.append("activity_spike")

        # 5. Isolation indicator (e.g., contact only through a third party)
        if acct.get("third_party_contact_only", False):
            flags.append("possible_isolation_indicator")

        return flags


# ----------------------------------------------------------------------
# Unsupervised anomaly scoring
# ----------------------------------------------------------------------
class ElderAnomalyScorer:
    """Isolation Forest anomaly scoring over account-behavior features."""

    def __init__(self, contamination: float = 0.03, random_state: int = 42):
        if not _SKLEARN:
            raise ImportError(
                "scikit-learn is required for anomaly scoring. "
                "Install it with: pip install scikit-learn"
            )
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=200, contamination=contamination, random_state=random_state
        )
        self._fitted = False

    def fit(self, X: pd.DataFrame):
        self.model.fit(self.scaler.fit_transform(X))
        self._fitted = True
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Scorer must be fitted before scoring.")
        raw = -self.model.decision_function(self.scaler.transform(X))
        return (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)


# ----------------------------------------------------------------------
# Combined detector
# ----------------------------------------------------------------------
class ElderFraudDetector:
    NUMERIC_FEATURES = [
        "recent_withdrawal", "avg_monthly_withdrawal",
        "new_payee_amount", "recent_monthly_txns", "baseline_monthly_txns",
    ]

    def __init__(self, config: ElderFraudConfig = None, contamination: float = 0.03):
        self.rules = RuleBasedElderFraud(config)
        self.scorer = ElderAnomalyScorer(contamination=contamination) if _SKLEARN else None

    def fit(self, df: pd.DataFrame):
        if self.scorer is not None:
            self.scorer.fit(df[self.NUMERIC_FEATURES].fillna(0))
        return self

    def evaluate(self, df: pd.DataFrame, anomaly_threshold: float = 0.6) -> pd.DataFrame:
        results = df.copy()
        results["red_flags"] = results.apply(
            lambda r: self.rules.flag_account(r.to_dict()), axis=1
        )
        results["n_red_flags"] = results["red_flags"].apply(len)

        if self.scorer is not None:
            results["anomaly_score"] = self.scorer.score(
                results[self.NUMERIC_FEATURES].fillna(0)
            )
        else:
            results["anomaly_score"] = 0.0

        results["needs_review"] = (
            (results["n_red_flags"] > 0) | (results["anomaly_score"] >= anomaly_threshold)
        )
        return results


# ----------------------------------------------------------------------
# Synthetic data generator
# ----------------------------------------------------------------------
def generate_synthetic_accounts(n: int = 1500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    avg_withdrawal = rng.gamma(2.0, 400.0, size=n)
    baseline_txns = rng.poisson(8, size=n).astype(float)

    df = pd.DataFrame({
        "account_id": np.arange(n),
        "avg_monthly_withdrawal": np.round(avg_withdrawal, 2),
        "recent_withdrawal": np.round(avg_withdrawal * rng.uniform(0.5, 1.5, size=n), 2),
        "new_payee": rng.random(n) < 0.05,
        "new_payee_amount": np.round(rng.uniform(0, 500, size=n), 2),
        "days_since_account_change": rng.integers(1, 400, size=n),
        "baseline_monthly_txns": baseline_txns,
        "recent_monthly_txns": np.round(baseline_txns * rng.uniform(0.7, 1.4, size=n), 0),
        "third_party_contact_only": rng.random(n) < 0.02,
    })

    # Inject exploitation-like patterns
    idx = rng.choice(n, size=int(0.04 * n), replace=False)
    df.loc[idx, "recent_withdrawal"] = df.loc[idx, "avg_monthly_withdrawal"] * rng.uniform(6, 12, size=len(idx))
    df.loc[idx, "new_payee"] = True
    df.loc[idx, "new_payee_amount"] = rng.uniform(2500, 9000, size=len(idx))
    df.loc[idx, "days_since_account_change"] = rng.integers(1, 20, size=len(idx))
    return df


# ----------------------------------------------------------------------
# Demonstration
# ----------------------------------------------------------------------
def main():
    print("=" * 62)
    print("Elder Financial Fraud Protection Toolkit — Demonstration")
    print("(Synthetic data; research/demo use only)")
    print("=" * 62)

    df = generate_synthetic_accounts(n=1500)
    print(f"\nGenerated {len(df)} synthetic account profiles.")

    detector = ElderFraudDetector(contamination=0.04)
    detector.fit(df)
    results = detector.evaluate(df, anomaly_threshold=0.6)

    n_review = int(results["needs_review"].sum())
    print(f"Accounts needing review: {n_review} "
          f"({100 * n_review / len(results):.1f}%)")

    all_flags = [f for flags in results["red_flags"] for f in flags]
    if all_flags:
        print("\nRed-flag breakdown:")
        for flag, count in pd.Series(all_flags).value_counts().items():
            print(f"  {flag:32s} {count}")

    top = results.sort_values("anomaly_score", ascending=False).head(5)
    print("\nTop 5 highest anomaly-score accounts:")
    print(top[["account_id", "recent_withdrawal", "avg_monthly_withdrawal",
               "n_red_flags", "anomaly_score"]].to_string(index=False))

    print("\nDone. This is a demonstration on synthetic data only.")


if __name__ == "__main__":
    main()
