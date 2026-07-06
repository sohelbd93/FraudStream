"""
aml_detection.py
================
Anti-Money Laundering (AML) Transaction Monitoring Toolkit
Part of the Fraud Detection Toolkit.

Combines rule-based red flags (structuring, velocity, high-risk jurisdictions,
rapid movement of funds) with unsupervised anomaly scoring (Isolation Forest)
to flag potentially suspicious transactions for review.

This is a research / demonstration tool. It is trained and demonstrated on
SYNTHETIC data generated within this script. It is not a production compliance
system and should not be used as the sole basis for any regulatory decision.

Author: Nur Mohammad
License: MIT
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    _SKLEARN = True
except ImportError:  # graceful fallback if sklearn not installed
    _SKLEARN = False


# ----------------------------------------------------------------------
# Configuration for rule-based red flags
# ----------------------------------------------------------------------
@dataclass
class AMLConfig:
    """Thresholds for rule-based AML red flags."""
    structuring_threshold: float = 10000.0     # currency reporting threshold
    structuring_band: float = 1000.0           # amounts just under the threshold
    high_velocity_count: int = 10              # txns per account per day
    rapid_movement_hours: int = 24             # withdrawal soon after deposit
    large_cash_threshold: float = 15000.0
    high_risk_countries: List[str] = field(
        default_factory=lambda: ["XX", "YY", "ZZ"]  # placeholder ISO codes
    )


# ----------------------------------------------------------------------
# Rule-based red-flag engine
# ----------------------------------------------------------------------
class RuleBasedAML:
    """Deterministic AML red-flag detection based on known typologies."""

    def __init__(self, config: AMLConfig = None):
        self.config = config or AMLConfig()

    def flag_transaction(self, txn: Dict) -> List[str]:
        """Return a list of red-flag reasons for a single transaction."""
        flags = []
        c = self.config
        amount = txn.get("amount", 0.0)

        # 1. Structuring: amounts deliberately just below the reporting threshold
        if c.structuring_threshold - c.structuring_band <= amount < c.structuring_threshold:
            flags.append("possible_structuring")

        # 2. Large cash transaction
        if txn.get("type") == "cash" and amount >= c.large_cash_threshold:
            flags.append("large_cash_transaction")

        # 3. High-risk jurisdiction
        if txn.get("counterparty_country") in c.high_risk_countries:
            flags.append("high_risk_jurisdiction")

        # 4. Rapid movement of funds (deposit followed quickly by withdrawal)
        if txn.get("hours_since_deposit") is not None:
            if (txn.get("type") == "withdrawal"
                    and txn["hours_since_deposit"] <= c.rapid_movement_hours):
                flags.append("rapid_movement_of_funds")

        # 5. High account velocity
        if txn.get("daily_txn_count", 0) >= c.high_velocity_count:
            flags.append("high_account_velocity")

        return flags


# ----------------------------------------------------------------------
# Unsupervised anomaly scoring
# ----------------------------------------------------------------------
class AnomalyScorer:
    """Isolation Forest anomaly scoring over numeric transaction features."""

    def __init__(self, contamination: float = 0.02, random_state: int = 42):
        if not _SKLEARN:
            raise ImportError(
                "scikit-learn is required for anomaly scoring. "
                "Install it with: pip install scikit-learn"
            )
        self.contamination = contamination
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=random_state,
        )
        self._fitted = False

    def fit(self, X: pd.DataFrame):
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs)
        self._fitted = True
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Return anomaly scores in [0, 1]; higher = more anomalous."""
        if not self._fitted:
            raise RuntimeError("AnomalyScorer must be fitted before scoring.")
        Xs = self.scaler.transform(X)
        # decision_function: higher = more normal. Invert & normalize to [0,1].
        raw = -self.model.decision_function(Xs)
        return (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)


# ----------------------------------------------------------------------
# Combined detector
# ----------------------------------------------------------------------
class AMLDetector:
    """Combines rule-based red flags with unsupervised anomaly scoring."""

    NUMERIC_FEATURES = ["amount", "daily_txn_count", "hours_since_deposit"]

    def __init__(self, config: AMLConfig = None, contamination: float = 0.02):
        self.rules = RuleBasedAML(config)
        self.scorer = AnomalyScorer(contamination=contamination) if _SKLEARN else None

    def fit(self, df: pd.DataFrame):
        if self.scorer is not None:
            X = df[self.NUMERIC_FEATURES].fillna(0)
            self.scorer.fit(X)
        return self

    def evaluate(self, df: pd.DataFrame, anomaly_threshold: float = 0.6) -> pd.DataFrame:
        """Return the dataframe annotated with red flags and anomaly scores."""
        results = df.copy()

        # Rule-based flags
        results["red_flags"] = results.apply(
            lambda row: self.rules.flag_transaction(row.to_dict()), axis=1
        )
        results["n_red_flags"] = results["red_flags"].apply(len)

        # Anomaly scores
        if self.scorer is not None:
            X = results[self.NUMERIC_FEATURES].fillna(0)
            results["anomaly_score"] = self.scorer.score(X)
        else:
            results["anomaly_score"] = 0.0

        # Combined decision: flag for review if any red flag OR high anomaly score
        results["flagged_for_review"] = (
            (results["n_red_flags"] > 0) | (results["anomaly_score"] >= anomaly_threshold)
        )
        return results


# ----------------------------------------------------------------------
# Synthetic data generator (for demonstration)
# ----------------------------------------------------------------------
def generate_synthetic_transactions(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic transaction data with a small fraction of suspicious ones."""
    rng = np.random.default_rng(seed)

    amount = rng.gamma(shape=2.0, scale=1500.0, size=n)
    daily_txn_count = rng.poisson(lam=3, size=n)
    hours_since_deposit = rng.integers(1, 200, size=n).astype(float)
    txn_type = rng.choice(["transfer", "cash", "withdrawal", "deposit"], size=n)
    country = rng.choice(["US", "CA", "GB", "DE", "XX", "YY"], size=n,
                         p=[0.55, 0.15, 0.12, 0.1, 0.05, 0.03])

    df = pd.DataFrame({
        "txn_id": np.arange(n),
        "amount": np.round(amount, 2),
        "type": txn_type,
        "counterparty_country": country,
        "daily_txn_count": daily_txn_count,
        "hours_since_deposit": hours_since_deposit,
    })

    # Inject a few clear suspicious patterns
    idx = rng.choice(n, size=int(0.03 * n), replace=False)
    df.loc[idx[:len(idx)//2], "amount"] = rng.uniform(9200, 9900, size=len(idx)//2)  # structuring
    df.loc[idx[len(idx)//2:], "type"] = "withdrawal"
    df.loc[idx[len(idx)//2:], "hours_since_deposit"] = rng.uniform(1, 12, size=len(idx) - len(idx)//2)
    df.loc[idx[len(idx)//2:], "daily_txn_count"] = rng.integers(12, 25, size=len(idx) - len(idx)//2)
    return df


# ----------------------------------------------------------------------
# Demonstration
# ----------------------------------------------------------------------
def main():
    print("=" * 62)
    print("AML Transaction Monitoring Toolkit — Demonstration")
    print("(Synthetic data; research/demo use only)")
    print("=" * 62)

    df = generate_synthetic_transactions(n=2000)
    print(f"\nGenerated {len(df)} synthetic transactions.")

    detector = AMLDetector(contamination=0.03)
    detector.fit(df)
    results = detector.evaluate(df, anomaly_threshold=0.6)

    n_flagged = int(results["flagged_for_review"].sum())
    print(f"Transactions flagged for review: {n_flagged} "
          f"({100 * n_flagged / len(results):.1f}%)")

    # Show the red-flag breakdown
    all_flags = [f for flags in results["red_flags"] for f in flags]
    if all_flags:
        print("\nRed-flag breakdown:")
        for flag, count in pd.Series(all_flags).value_counts().items():
            print(f"  {flag:28s} {count}")

    # Show a few of the highest-risk transactions
    top = results.sort_values("anomaly_score", ascending=False).head(5)
    print("\nTop 5 highest anomaly-score transactions:")
    print(top[["txn_id", "amount", "type", "counterparty_country",
               "n_red_flags", "anomaly_score"]].to_string(index=False))

    print("\nDone. This is a demonstration on synthetic data only.")


if __name__ == "__main__":
    main()
