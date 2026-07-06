# Fraud Detection Toolkit

**Rule-based + machine learning anomaly detection for AML transaction monitoring and elder financial fraud protection. A research / demonstration toolkit trained on synthetic data.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

---

## Overview

This repository contains two standalone financial-fraud detection scripts that combine **rule-based red flags** (encoding known fraud typologies) with **unsupervised anomaly scoring** (Isolation Forest). Together they demonstrate a hybrid approach to two documented and growing categories of U.S. financial crime:

1. **`aml_detection.py`** — Anti-Money Laundering (AML) transaction monitoring
2. **`elder_fraud_protection.py`** — Financial-exploitation protection for older adults

Both scripts are self-contained, runnable out of the box, and demonstrated on **synthetic data generated within each script**. They are research and demonstration tools — not production compliance systems.

---

## Motivation

Financial fraud is a documented and escalating U.S. national concern. The FBI Internet Crime Complaint Center reported record cyber-enabled crime losses in 2025, with older Americans among the most heavily targeted groups. Effective fraud detection increasingly depends on combining human-defined red flags with data-driven anomaly detection that can surface suspicious patterns rule-based systems miss.

This toolkit illustrates that hybrid approach in a transparent, reproducible form, making the core techniques accessible to researchers, students, and smaller institutions that lack proprietary systems.

---

## Components

### 1. AML Transaction Monitoring (`aml_detection.py`)

Combines rule-based AML red flags with unsupervised anomaly scoring:

**Rule-based red flags**
- Possible structuring (amounts just below reporting thresholds)
- Large cash transactions
- High-risk jurisdictions
- Rapid movement of funds (deposit quickly followed by withdrawal)
- High account velocity

**Anomaly scoring** — Isolation Forest over numeric transaction features, producing a normalized anomaly score in `[0, 1]`.

### 2. Elder Financial Fraud Protection (`elder_fraud_protection.py`)

Detects behavioral patterns associated with financial exploitation of older adults:

**Rule-based red flags**
- Sudden large withdrawals relative to account baseline
- Large payments to newly added payees
- Recent changes to contact or beneficiary details
- Sudden spikes in account activity
- Isolation indicators

**Anomaly scoring** — Isolation Forest over account-behavior features.

---

## Installation

```bash
git clone https://github.com/sohelbd93/fraud-detection-toolkit.git
cd fraud-detection-toolkit
pip install -r requirements.txt
```

---

## Usage

Each script runs a self-contained demonstration on synthetic data:

```bash
python aml_detection.py
python elder_fraud_protection.py
```

Each will generate synthetic data, apply both the rule-based and anomaly-scoring layers, and print the flagged transactions/accounts along with a breakdown of red flags and the highest-risk cases.

### Using the detectors programmatically

```python
from aml_detection import AMLDetector, generate_synthetic_transactions

df = generate_synthetic_transactions(n=2000)
detector = AMLDetector(contamination=0.03).fit(df)
results = detector.evaluate(df, anomaly_threshold=0.6)

flagged = results[results["flagged_for_review"]]
print(flagged[["txn_id", "amount", "red_flags", "anomaly_score"]])
```

```python
from elder_fraud_protection import ElderFraudDetector, generate_synthetic_accounts

df = generate_synthetic_accounts(n=1500)
detector = ElderFraudDetector(contamination=0.04).fit(df)
results = detector.evaluate(df)

review = results[results["needs_review"]]
print(review[["account_id", "recent_withdrawal", "red_flags", "anomaly_score"]])
```

---

## Design Notes

- **Hybrid detection.** Rule-based flags capture known, explainable typologies; the anomaly scorer surfaces unusual patterns not covered by explicit rules. A case is flagged if *either* layer triggers.
- **Explainability.** Every rule-based flag is a named, human-readable reason, supporting review and auditability.
- **Configurable thresholds.** Detection thresholds are exposed through dataclass configuration objects and can be tuned to an institution's risk tolerance.

---

## Important Disclaimer

These scripts are **research and demonstration tools trained on synthetic data**. They are **not** production compliance systems, and they must not be used as the sole basis for any regulatory decision or any decision affecting a real individual. Real deployment would require validation on real data, regulatory review, and appropriate governance.

---

## Roadmap

- [ ] Add supervised models (gradient boosting) alongside the unsupervised layer
- [ ] Add SHAP-based explanations for anomaly scores
- [ ] Add streaming / real-time scoring interface
- [ ] Benchmark against public datasets (IEEE-CIS, PaySim)
- [ ] Add concept-drift monitoring

---

## License

MIT License — see the [LICENSE](LICENSE) file.

---

## Author

**Nur Mohammad**
Researcher, Applied Data Science
IEEE Senior Member

---

## Acknowledgments

Built on the open-source Python ecosystem: NumPy, pandas, and scikit-learn.
