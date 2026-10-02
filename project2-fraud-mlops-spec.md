# Project 2: Real-Time Fraud Detection with Continuous Training
## Specification Document

> **Companion to** [`project1-rag-spec.md`](./project1-rag-spec.md).
> Project 1 demonstrates building *with* models. This project demonstrates **operating**
> one — the harder and rarer half of the Forward Deployed Engineer skill set.

---

## 0. Non-negotiables

Invariants that hold across every milestone. If a design decision conflicts with one of
these, the decision is wrong — not the invariant. (Borrowed from Spec Kit's
`constitution` concept; these are re-read at the start of every phase.)

1. **Never evaluate on ROC-AUC.** At ~3.5% positives it flatters everything. PR-AUC and
   recall-at-fixed-FPR are the only headline metrics.
2. **Never split randomly.** Fraud data is temporal. A random split leaks the future into
   training and inflates every number. Split by time, always.
3. **The deployed artifact is a model *plus* an operating point.** A threshold is not a
   deployment detail — it is derived from a cost matrix and re-derived on every retrain.
4. **A feature is defined once.** If a feature can be computed two ways, train/serve skew
   is already present. The feature store is the single definition site.
5. **No metric is trustworthy until its labels have matured.** Anything computed on
   transactions younger than the chargeback window is a proxy, and must be labelled as one.
6. **Endpoints are torn down between sessions.** Cost discipline is part of the exercise.
7. **Every automated action must be reversible.** If the loop can deploy, it must be able
   to roll back without a human.

---

## 1. Problem Statement

A payment processor scores every card transaction in real time and returns approve /
decline / review. Two properties make this materially harder than a standard
classification deployment:

**The model is obsolete the moment it ships.** Fraud is adversarial. Rings discover a
weakness, exploit it for days, and move on when it closes. A model trained on last
quarter's patterns degrades continuously, and the degradation is *caused by* the model's
own success. Static deployment is not viable.

**You cannot measure quality when you need to.** A fraudulent transaction is confirmed by
a chargeback, which arrives 30–90 days later. Today's model quality is unknowable today.
Every monitoring and retraining decision has to be made on evidence that has not matured.

The deliverable is therefore **not a fraud model**. It is a system that retrains,
evaluates, and redeploys itself without a human in the loop, with a human gate only where
risk demands one — and that can prove it did so safely.

### 1.1 What this demonstrates

| Capability | Where it shows up |
|---|---|
| Feature engineering under real data pathology | Milestone A — missingness, cardinality, temporal leakage |
| Reproducible training with imbalance handling | Milestone B |
| Automated quality gating | Milestone C — challenger vs. champion |
| Low-latency production serving | Milestone D — p99 < 100ms |
| Drift detection with delayed ground truth | Milestone E |
| **Closed-loop retraining with safe rollback** | **Milestone F — the point of the project** |
| Explaining a decision to a non-ML stakeholder | Milestone G — SHAP surface |

---

## 2. System Overview

```
                                    ┌──────────────────────────┐
   transaction ──────────────────►  │  Online Feature Store    │
                                    │  (<10ms lookup)          │
                                    └────────────┬─────────────┘
                                                 │ feature vector
                                                 ▼
                                    ┌──────────────────────────┐
                                    │  Real-time Endpoint      │
                                    │  XGBoost, p99 < 100ms    │
                                    └────────────┬─────────────┘
                                                 │ score
                                                 ▼
                                    ┌──────────────────────────┐
                                    │  Threshold (from cost    │──► approve /
                                    │  matrix) → decision      │    decline / review
                                    └────────────┬─────────────┘
                                                 │ capture
                                                 ▼
   ┌─────────────────┐              ┌──────────────────────────┐
   │ Offline Feature │◄─────────────│  Model Monitor           │
   │ Store (S3)      │              │  data quality · model    │
   │                 │              │  quality · bias          │
   └────────┬────────┘              └────────────┬─────────────┘
            │                                    │ breach
            │                                    ▼
            │                       ┌──────────────────────────┐
            │                       │  CloudWatch Alarm        │
            │                       └────────────┬─────────────┘
            │                                    │
            │                                    ▼
            │                       ┌──────────────────────────┐
            │                       │  EventBridge Rule        │
            │                       └────────────┬─────────────┘
            │                                    │
            ▼                                    ▼
   ┌──────────────────────────────────────────────────────────┐
   │  SageMaker Pipeline                                       │
   │  process → train → evaluate vs champion → ConditionStep  │
   └────────────────────────┬─────────────────────────────────┘
                            │ passes gate
                            ▼
                 ┌──────────────────────┐
                 │  Model Registry      │
                 │  (approval status)   │
                 └──────────┬───────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │  Blue/Green Canary   │──► auto-rollback on alarm
                 └──────────────────────┘
```

**Two loops, deliberately separated:**

- **Fast loop (milliseconds)** — feature lookup → score → threshold → decision.
- **Slow loop (days to weeks)** — monitor → alarm → retrain → gate → canary deploy.

The slow loop is the project. The fast loop is table stakes.

---

## 3. Data Architecture

### 3.1 Source dataset

**IEEE-CIS Fraud Detection** (Kaggle / Vesta Corporation).

| Property | Value |
|---|---|
| Transactions | ~590,540 (train) |
| Raw columns | 434 across two tables |
| Fraud rate | ~3.5% |
| Tables | `train_transaction.csv`, `train_identity.csv` (join on `TransactionID`) |

**Why this dataset and not ULB credit-card.** ULB (284k rows, 0.17% fraud) is cleaner, but
its features are already PCA-transformed into `V1..V28`. That kills the feature-engineering
story entirely and makes the feature store decorative — there is nothing to define once and
reuse. IEEE-CIS has raw, semantically meaningful fields with genuine pathology, which is
the point.

### 3.2 The pathology (this is a feature, not a bug)

| Problem | Reality in the data | Why it matters |
|---|---|---|
| **Missingness** | Many `V*` columns >70% null; `dist2` ~93% null; the identity table covers only ~24% of transactions | Imputation strategy is a modelling decision that must be identical in training and serving |
| **High cardinality** | `card1` has ~13k distinct values; `P_emaildomain` has a long tail | Naive one-hot explodes; target encoding leaks unless fit inside the CV fold |
| **No wall-clock timestamp** | `TransactionDT` is a *seconds offset* from an undisclosed reference, not a datetime | Cannot join to external calendars; ordering is reliable, absolute time is not |
| **Anonymised semantics** | `C1..C14` are counts of *something*; `D1..D15` are timedeltas to *something* | Forces you to reason from distributions rather than domain names |

### 3.3 Temporal splitting — mandatory

`TransactionDT` is monotonic. Split on it:

| Split | Range | Purpose |
|---|---|---|
| Train | first 70% by `TransactionDT` | Model fitting |
| Validation | next 15% | Hyperparameters, threshold derivation |
| **Frozen holdout** | final 15% | Champion/challenger gate — **never** touched during development |

A random split leaks future card behaviour into training via the `C*` count columns and
inflates PR-AUC substantially. The frozen holdout is written once and treated as immutable;
if it is ever used for tuning, the gate in Milestone C becomes meaningless.

### 3.4 Simulated production stream

Real-time traffic is simulated by replaying the final 15% in `TransactionDT` order at a
configurable rate. This provides:

- Endpoint traffic for latency measurement (Milestone D)
- Data-capture volume for Model Monitor baselines (Milestone E)
- A drift injection point — shift a feature's distribution mid-replay to trigger the loop
  (Milestone F) rather than waiting for organic drift

---

## 4. Feature Architecture

### 4.1 Feature families

| Family | Examples | Rationale |
|---|---|---|
| **Raw pass-through** | `TransactionAmt`, `ProductCD`, `card4`, `card6` | Baseline signal |
| **Velocity** | txns per `card1` in trailing 1h / 24h / 7d; amount sum per card per window | Fraud rings burst; velocity is the single most predictive engineered family |
| **Aggregate deviation** | `TransactionAmt` ÷ mean amount for that `card1`; ÷ mean for that `addr1` | Catches "this purchase is unusual *for this card*" |
| **Categorical encoding** | Frequency encoding for high-cardinality; target encoding fit **inside** the fold | Frequency encoding is leak-free and cheap; target encoding is stronger but must be fold-local |
| **Missingness indicators** | `is_null_dist2`, count of null `V*` per row | Missingness is itself signal in this dataset |
| **Identity join** | `DeviceType`, `DeviceInfo`, `id_*` where present | Present for ~24% of rows; absence is informative |

### 4.2 SageMaker Feature Store

Two feature groups, both written by the same processing job:

| Group | Record identifier | Event time | Store |
|---|---|---|---|
| `fraud-transaction-features` | `TransactionID` | `TransactionDT` (normalised to epoch seconds) | Online + Offline |
| `fraud-card-aggregates` | `card1` | last-updated timestamp | Online + Offline |

- **Offline store** — S3/Parquet, Glue-catalogued, Athena-queryable. Feeds training and
  point-in-time-correct backfills.
- **Online store** — DynamoDB-backed, single-digit-millisecond `GetRecord`. Feeds serving.

**Velocity features are precomputed into `fraud-card-aggregates`, not computed at request
time.** Computing a 7-day rolling count inside a 100ms budget is not feasible; the
aggregate group is refreshed by a scheduled job and read as a single online lookup.

### 4.3 Why a feature store at all

This is the question an interviewer asks, and the answer must be precise:

> A feature store exists to make train/serve skew **structurally impossible**. Without one,
> the 24-hour velocity count is computed by a pandas `groupby` in a training notebook and
> by application code at serving time. Those two implementations will diverge — on window
> boundary semantics, on null handling, on timezone. The divergence is silent: the model
> trains fine, deploys fine, and quietly underperforms. Landing both paths on the same
> feature group with the same definition removes the class of bug rather than testing for it.

---

## 5. Model Strategy

### 5.1 Baseline — logistic regression

Not a formality. It establishes:
- A PR-AUC floor the tree model must beat by a stated margin
- A sanity check on the feature pipeline (a broken join shows up as a baseline that is too good)
- An interpretable coefficient view for the initial feature review

### 5.2 Production model — XGBoost

| Choice | Value | Rationale |
|---|---|---|
| Algorithm | XGBoost (SageMaker built-in or script mode) | Dominant on tabular; handles missing values natively via default-direction learning |
| Imbalance | `scale_pos_weight = n_neg / n_pos` (~27) | Reweights the gradient rather than resampling; keeps every row |
| Objective | `binary:logistic` | Calibrated-ish probabilities for thresholding |
| Eval metric | `aucpr` | Matches the headline metric; drives early stopping correctly |
| Early stopping | on validation `aucpr` | Prevents overfit without a fixed round count |

**Deliberately not** a neural network. On tabular fraud data with this shape, gradient
boosting wins on accuracy, trains in minutes not hours, and produces SHAP values cheaply —
which Milestone G requires. Choosing XGBoost is a defensible engineering decision, not a
capitulation.

### 5.3 Metrics

| Metric | Use |
|---|---|
| **PR-AUC (average precision)** | Headline. Threshold-independent, sensitive to the minority class |
| **Recall @ 0.5% FPR** | Operational. "Of all fraud, what fraction do we catch while declining ≤0.5% of good customers?" |
| **Expected cost @ chosen threshold** | The business number — see §6.4 |
| Precision / recall at deployed threshold | Reported, not optimised |
| ~~ROC-AUC~~ | **Recorded for comparison only, never gated on** — see §0.1 |

---

## 6. The Four Hard Problems

This section is the analogue of Project 1's "Agentic Patterns" — the part that makes this a
portfolio piece rather than a tutorial. Each problem is a real production failure mode that
most fraud tutorials do not mention.

### 6.1 Label delay

**The problem.** A chargeback confirms fraud 30–90 days after the transaction. Today's
labels describe transactions from two months ago. You cannot compute today's PR-AUC today.

**Consequence.** Model Monitor's *model-quality* job — the one that computes real accuracy
— can only ever run on matured data. If you wire a retraining trigger to it, the system
responds to a problem that started two months ago.

**Design.** Two monitoring tiers, explicitly labelled:

| Tier | Signal | Latency | Can trigger retrain? |
|---|---|---|---|
| **Proxy** | Prediction-score distribution shift; approval-rate change; feature drift vs. training baseline | Minutes | **Yes** |
| **Truth** | PR-AUC, recall@FPR on matured labels | 30–90 days | Yes, and audits the proxies |

The proxy tier drives the fast reaction. The truth tier arrives later and answers a second
question: *were the proxy alarms right?* A proxy that fires without a corresponding truth
degradation is a false alarm to be tuned out; a truth degradation with no preceding proxy
alarm is a monitoring gap.

**Implementation.** A reconciliation job runs on a schedule, joins captured predictions to
labels that have now matured, computes true metrics for that cohort, and writes them to
CloudWatch as a *lagged* metric series — plotted on the same dashboard as the proxies, offset
by the maturation window.

> **Interview framing.** *"I can't compute AUC on today's traffic, so I monitor score
> distribution and approval rate as leading indicators and reconcile true metrics on a
> 30–90 day lag. The proxies drive retraining; the truth tier audits whether the proxies
> were right."* This is the strongest single moment in the project.

### 6.2 Train/serve skew

**The problem.** The classic silent killer. A feature computed one way in a training
notebook and another way in serving code. Nothing errors. The model just underperforms in
production by an amount nobody can attribute.

**Design.** The feature store is the mitigation — one definition, two read paths (§4.3).

**Verification, because "we used a feature store" is not proof.** A skew-detection test
runs in CI: sample N transactions, compute their features through the training path
(Athena over the offline store) and the serving path (online `GetRecord`), and assert
element-wise equality within tolerance. A mismatch fails the build.

### 6.3 Feedback loop and selection bias

**The problem.** You only ever learn the truth about transactions you **approved**. A
declined transaction never generates a chargeback, so it never gets a label. Tomorrow's
training set is censored by today's model. Over successive retrains the model becomes
confident about the region of feature space it already approves, and blind to the region it
declines — including any part of that region it declines *wrongly*.

This is a genuine feedback loop, and most tutorials never mention it.

**Mitigation.** Hold out a small random-approval slice: approve ~0.5–1% of transactions
*regardless of score*, and label them when chargebacks mature. This slice is expensive — it
approves fraud on purpose — but it is the only unbiased estimate of performance in the
declined region.

Two uses:
1. **Unbiased evaluation.** True recall estimated on the random slice, not the approved
   population.
2. **Debiased training.** Inverse-propensity weighting, with the random slice supplying the
   propensity denominator.

**Scope note.** This project *implements* the random-approval slice and unbiased evaluation.
Full IPW-debiased retraining is documented and deferred (§14) — implementing it properly
needs more label volume than the replay produces.

### 6.4 Threshold ≠ accuracy

**The problem.** A model outputs a probability. A payment system must output a decision.
The mapping is a threshold, and the threshold is **not** an accuracy-maximising choice — it
is a cost-minimising one.

**Cost matrix.**

| | Actual fraud | Actual legitimate |
|---|---|---|
| **Declined** | ✅ Saved: transaction amount | ❌ Cost: lost margin + churn risk on a good customer (~$C_fp) |
| **Approved** | ❌ Cost: chargeback amount + fee (~$C_fn) | ✅ Correct |

Choose `t* = argmin_t [ C_fp · FP(t) + C_fn · FN(t) ]`, evaluated on the validation split.
Because `C_fn` scales with transaction amount while `C_fp` is roughly fixed per customer,
the optimal threshold is **amount-dependent** — a $12 transaction and a $4,000 transaction
should not face the same bar.

**The MLOps consequence, and the reason this is in the spec:** the threshold is part of the
deployed artifact. **Retraining must re-derive it, not inherit it.** A retrained model with
a stale threshold can be strictly worse than the model it replaced despite a better PR-AUC —
the score distribution shifted underneath a fixed cut point. The pipeline therefore stores
`{model_artifact, threshold, cost_matrix_version}` as one unit in the registry.

---

## 7. System Workflow — End to End

### 7.1 Inference path (fast loop, <100ms)

```
1. Request arrives: {TransactionID, card1, TransactionAmt, ProductCD, ...}
2. Online Feature Store GetRecord(card1)      → velocity + aggregate features   [~5-10ms]
3. Assemble feature vector (raw + fetched + derived)                            [~1ms]
4. Endpoint InvokeEndpoint → fraud probability                                  [~20-40ms]
5. Look up amount-banded threshold from the deployed artifact                   [~0ms]
6. Decision: p > t_high → decline | t_low < p ≤ t_high → review | else approve
7. Async: write {features, score, decision} to the capture S3 prefix
```

Budget: p99 < 100ms end to end, of which the endpoint owns ~40ms.

### 7.2 Retraining path (slow loop)

```
1.  Model Monitor job runs on captured data (hourly for data quality)
2.  Feature drift or score-distribution shift breaches threshold
3.  → CloudWatch alarm transitions to ALARM
4.  → EventBridge rule matches the state change
5.  → StartPipelineExecution on the SageMaker Pipeline
6.  ProcessingStep   : rebuild features from the offline store
7.  TrainingStep     : XGBoost with scale_pos_weight on the new window
8.  ProcessingStep   : evaluate challenger on the FROZEN holdout
9.  ProcessingStep   : re-derive the threshold from the cost matrix   ← §6.4
10. ConditionStep    : challenger PR-AUC ≥ champion PR-AUC + margin?
      ├── no  → terminate, emit a CloudWatch metric, no deployment
      └── yes → RegisterModel(status = PendingManualApproval | Approved)
11. Approved → blue/green canary: 10% traffic for N minutes
12. Canary alarm (latency, error rate, score distribution) breaches?
      ├── yes → auto-rollback to previous endpoint config
      └── no  → shift 100%, retire the old variant
```

Steps 3–12 run with **no human action**. That is the demonstrable claim.

### 7.3 The human gate

The registry's approval status is the deliberate human control point, and its setting is a
policy decision the spec makes explicitly:

| Trigger | Approval mode | Why |
|---|---|---|
| Scheduled retrain (weekly, no drift) | Auto-approve | Routine refresh, low risk |
| Drift-triggered retrain | Auto-approve | Speed is the point; the canary is the safety net |
| Cost-matrix change | **Manual** | Changes business policy, not just model weights |
| Feature schema change | **Manual** | Structural — a bad schema can pass the gate and still break serving |

---

## 8. API Design

### 8.1 Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/score` | Score one transaction, return decision |
| `POST` | `/score/batch` | Score up to 500 transactions |
| `GET` | `/explain/{transaction_id}` | SHAP attribution for a prior decision |
| `GET` | `/model/current` | Deployed model version, threshold, deployed-at |
| `GET` | `/monitor/drift` | Current drift status per monitored feature |
| `GET` | `/monitor/retrains` | Retrain history: trigger, outcome, gate result |

### 8.2 Response schema

```json
{
  "transaction_id": "3577539",
  "fraud_probability": 0.8734,
  "decision": "decline",
  "threshold_applied": 0.71,
  "threshold_band": "amount_gt_1000",
  "model_version": "fraud-xgb-v14",
  "latency_ms": 38,
  "explanation": {
    "top_features": [
      {"feature": "card1_txn_count_1h",   "value": 17,     "shap": 0.42},
      {"feature": "amt_ratio_to_card_mean","value": 8.3,    "shap": 0.31},
      {"feature": "P_emaildomain_freq",    "value": 0.0002, "shap": 0.11}
    ],
    "base_value": 0.035
  }
}
```

`base_value` is the population fraud rate — the SHAP baseline. Including it makes the
attribution readable: *"we start at 3.5% and these three features carry it to 87%."*

---

## 9. Observability & Monitoring

### 9.1 Model Monitor jobs

| Job | Baseline | Schedule | Detects |
|---|---|---|---|
| **Data quality** | Feature distributions from the training set | Hourly | Input drift, schema violations, null-rate change |
| **Model quality** | Metrics on the frozen holdout | Daily, on matured labels only | Real PR-AUC / recall degradation |
| **Bias drift** | DPPL on protected-proxy segments from training | Daily | Decision rates diverging across segments |
| **Explainability** | SHAP global attributions at training | Weekly | Feature-importance shift (a model relying on new signal) |

### 9.2 Custom CloudWatch metrics

Emitted by the serving layer, because Model Monitor does not cover them:

| Metric | Alarm condition | Why |
|---|---|---|
| `ScoreDistribution.p50` / `.p95` | ±2σ from the training-time distribution | Fastest proxy for silent degradation |
| `ApprovalRate` | ±3pp from trailing 7-day mean | Business-visible symptom |
| `ReviewQueueDepth` | > capacity | Threshold band is mis-set |
| `FeatureStoreLookupLatency.p99` | > 15ms | The 100ms budget is at risk |
| `EndpointLatency.p99` | > 80ms | Headroom alarm before the SLO breaches |
| `RetrainOutcome` | — | Dimensioned by trigger and gate result; drives the dashboard in §9.3 |

### 9.3 Retrain history dashboard

The single artifact that proves the loop works. Per retrain event:

```
trigger        drift(card1_txn_count_1h) | scheduled | manual
started_at     2026-04-02T14:22:11Z
champion       fraud-xgb-v13  PR-AUC 0.847
challenger     fraud-xgb-v14  PR-AUC 0.863
margin         +0.016  (gate: >= +0.010)   → PASS
threshold      0.68 → 0.71  (re-derived)
deployed       canary 10% @ 14:41 → 100% @ 14:56
rollback       no
```

A screenshot of this table with several rows — including at least one `gate: FAIL` and one
`rollback: yes` — is the strongest single artifact the project produces.

---

## 10. Infrastructure

### 10.1 Component map

| Component | Service | Config |
|---|---|---|
| Feature store | SageMaker Feature Store | Online (DynamoDB) + Offline (S3/Parquet, Glue) |
| Training | SageMaker Training Job | `ml.m5.xlarge`, spot where possible |
| Registry | SageMaker Model Registry | One `ModelPackageGroup`, versioned |
| Serving (dev) | **Serverless Inference** | Scale-to-zero — no idle cost |
| Serving (demo) | Real-time endpoint | `ml.m5.large`, autoscaling 1–3 |
| Monitoring | SageMaker Model Monitor | Four job definitions (§9.1) |
| Orchestration | SageMaker Pipelines | One pipeline, parameterised by trigger |
| Eventing | EventBridge | Alarm state-change rule → `StartPipelineExecution` |
| Demo UI | Streamlit on the local machine or a small EC2 | Reuses the Project 1 UI pattern |

### 10.2 Latency budget

| Stage | Budget | Notes |
|---|---|---|
| Online feature lookup | 10ms | Single `GetRecord`; batch if more groups are added |
| Feature assembly | 5ms | Pure Python; no I/O |
| Endpoint inference | 40ms | XGBoost on `ml.m5.large`, single-row |
| Threshold + decision | 1ms | Dictionary lookup |
| Network + serialization | 20ms | |
| **Headroom** | **24ms** | |
| **Total p99 target** | **< 100ms** | |

### 10.3 Cost control

The endpoint is the only meaningful spend. Discipline:

- **Serverless inference during development** — scale-to-zero, pay per request
- **Provisioned endpoint only during latency benchmarking and the demo**, torn down after
- **Spot instances for training jobs** — retraining is interruptible by design
- **Simulate drift by shifting a feature distribution in the replay**, never by waiting
- **A teardown script** (`make down`) that deletes endpoints, monitor schedules, and
  EventBridge rules in one command

Target: **under $50 total.** A cost check runs at the end of every working session.

---

## 11. Development Phases

| Milestone | Substance | Exit criterion |
|---|---|---|
| **A** · Features + Feature Store | Velocity, aggregates, encoding, missingness indicators. Both stores populated. Skew test in CI. | Athena query and online `GetRecord` return identical vectors for the same `TransactionID` |
| **B** · Training | Logistic baseline, then XGBoost with `scale_pos_weight`. Temporal split enforced. | Challenger beats baseline PR-AUC by a stated margin on the frozen holdout |
| **C** · Registry + gate | `ModelPackageGroup`, evaluation step, `ConditionStep`. | A deliberately-worse model is registered and **rejected** by the gate |
| **D** · Serving | Endpoint, autoscaling, blue/green canary, rollback alarm. | p99 < 100ms under replay load; a bad deploy auto-rolls-back |
| **E** · Monitoring | Four Model Monitor jobs + custom metrics + alarms. | Injected drift raises a CloudWatch alarm within one monitoring interval |
| **F** · **The loop** | EventBridge → Pipeline → gate → canary deploy. | **Drift injection produces a deployed model with zero human action, with run history to prove it** |
| **G** · Demo surface | Score + SHAP + decision; drift and retrain-history dashboard. | A non-ML person can submit a transaction and understand the answer |

**Order matters.** A before B (features gate training). C before D (never deploy through an
ungated path, even once — the habit is the point). E before F (you cannot close a loop whose
trigger doesn't exist).

**Milestone A is the Spec Kit pilot.** It is the most code-shaped and least
infrastructure-shaped milestone, so it is where a generate-tasks-then-implement workflow has
the best chance of paying for itself. Milestones B–G proceed by hand unless the pilot proves
otherwise.

---

## 12. Key Design Decisions & Trade-offs

### Real AWS vs. LocalStack

**Chose real AWS.** LocalStack can imitate the API surface but not Model Monitor,
deployment guardrails, or alarm-driven rollback — which is milestone F, the entire point.
On LocalStack the continuous-training loop becomes a story rather than a run history. The
cost (~$50 with discipline) buys an authentic artifact and screenshots that cannot be faked.

### IEEE-CIS vs. ULB credit-card

**Chose IEEE-CIS.** ULB is cleaner and smaller, but PCA'd features eliminate feature
engineering, which eliminates the reason for a feature store, which eliminates the
train/serve-skew argument (§6.2). The pathology in IEEE-CIS is the curriculum.

### XGBoost vs. a neural network

**Chose XGBoost.** Wins on tabular data of this shape, trains in minutes, handles missing
values natively, and produces cheap SHAP values that Milestone G needs. Reaching for a deep
model here would be a worse engineering decision presented as a more impressive one.

### Feature store vs. computing features in the serving path

**Chose the feature store**, and the reason is stated precisely in §4.3: it converts
train/serve skew from a bug you test for into a bug that cannot occur. The cost is
infrastructure and a refresh job for the aggregates.

### Auto-approve vs. manual approval in the registry

**Chose auto-approve for weight-only retrains, manual for policy and schema changes**
(§7.3). Fully manual defeats the project's thesis. Fully automatic ignores that a
cost-matrix change is a business decision wearing a model's clothes.

### Scheduled retraining vs. drift-triggered

**Chose both.** Scheduled catches slow decay that never breaches a drift threshold;
drift-triggered catches sudden regime change. They are complementary failure detectors, and
the pipeline is parameterised by trigger so the history distinguishes them.

---

## 13. Success Criteria

| # | Criterion | How it is proven |
|---|---|---|
| 1 | p99 latency < 100ms at the endpoint | Load test over the replay stream; CloudWatch p99 chart |
| 2 | PR-AUC beats the logistic baseline by a stated margin | Frozen-holdout evaluation, both numbers recorded |
| 3 | **A drift event triggers retraining and a safe redeploy with no human action** | Retrain-history table (§9.3) with the drift-triggered row |
| 4 | **Rollback works** | Deliberately register a degraded model; canary alarm fires; endpoint auto-reverts; recorded in the history table |
| 5 | The evaluation gate rejects a bad challenger | A `gate: FAIL` row that produced no deployment |
| 6 | Train/serve skew is detectable | CI skew test passes; a deliberately broken feature definition fails it |
| 7 | A decision is explainable to a non-ML stakeholder | SHAP surface in the demo UI |
| 8 | Total cost under $50 | AWS Cost Explorer screenshot |

Criteria 3 and 4 are the project. Everything else is supporting evidence.

---

## 14. Out of Scope

Named deliberately. Listing these reads as judgment; omitting them reads as ignorance.

| Deferred | Why |
|---|---|
| **Real payment rails** | No PSP integration. The replay stream is the traffic source. |
| **Streaming ingestion (Kinesis / Kafka)** | Adds infrastructure without adding to the MLOps thesis. Batch replay exercises the same code paths. |
| **Graph features on card–merchant networks** | Genuinely the strongest untapped signal in fraud, and a project of its own. Named because knowing it exists matters. |
| **Multi-region / DR** | Single region. Availability engineering is orthogonal to continuous training. |
| **GDPR / PCI compliance** | Real deployments need both. The dataset is anonymised and public; compliance would be theatre here. |
| **Full IPW-debiased retraining** | The random-approval slice is implemented and used for unbiased evaluation (§6.3); full inverse-propensity-weighted retraining needs more matured labels than the replay produces. |
| **Automated cost-matrix learning** | `C_fp` and `C_fn` are configured constants. Estimating customer lifetime value from data is a separate modelling problem. |
| **Human review-queue tooling** | The `review` decision is emitted; the analyst workflow that consumes it is not built. |

---

## 15. Relationship to Project 1

Not a separate exercise — the second half of one argument.

| Project 1 (by hand) | Project 2 (automated) |
|---|---|
| Fine-tune the embedder, evaluate against a baseline, decide to adopt | Retrain on drift, evaluate against the champion, gate the adoption |
| Truncate → re-embed → re-verify, run manually | Blue/green canary deploy with automatic rollback |
| Eval gate in `eval/run_eval.py`, run before commit | `ConditionStep` in a pipeline, run on every retrain |
| P@1 vs. recall@20 — choosing the metric that matches the architecture | PR-AUC vs. ROC-AUC — choosing the metric that matches the class balance |
| Guardrails written as code in the generation path | Guardrails written as alarms in the deployment path |

The sentence that ties them together:

> *In Project 1 I trained a model, measured it against a baseline, and made an adoption
> decision by hand — then discovered the metric I'd been optimising wasn't the one the
> architecture depended on. Project 2 is that same loop with the human removed: drift is the
> trigger, a frozen holdout is the judge, and a canary with auto-rollback is the safety net.
> Both projects are really about the same thing — knowing which number to trust, and
> building the system that acts on it.*

---

*Companion documents: [`project1-rag-spec.md`](./project1-rag-spec.md) ·
[`project1-earnings-rag/PROJECT_GUIDE.md`](./project1-earnings-rag/PROJECT_GUIDE.md) §9 for
the build-vs-buy analysis that applies equally here.*
