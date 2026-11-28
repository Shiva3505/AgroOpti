"""
System Architecture and Workflow Diagrams (Mermaid / text-art)
Saved as markdown for academic documentation.
"""
ARCHITECTURE_MD = """
# AgroOpti – System Architecture

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                     INPUT LAYER (Kaggle Datasets)               │
│  crop_production.csv │ crop_yield.csv │ train.csv │ Crop_rec.csv│
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                   DATA INGESTION & CLEANING                     │
│       Pandas-based preprocessing (preprocessing.py)            │
│  • Missing value handling  • Duplicate removal  • Normalisation │
└────────────────────────────┬────────────────────────────────────┘
                             │
               ┌─────────────┴──────────────┐
               │                            │
               ▼                            ▼
┌──────────────────────┐       ┌────────────────────────────────┐
│  PySpark Analytics   │       │   Machine Learning Training    │
│  spark_analytics.py  │       │   ml_models.py                 │
│  • State-wise agg    │       │   • RF / XGB / MLP Regressor   │
│  • Year trends       │       │   • Crop Recommendation RF     │
│  • Season analysis   │       │   • Fertilizer Classifier      │
│  • Spark SQL queries │       │   → Saved .pkl models          │
└──────────┬───────────┘       └────────────┬───────────────────┘
           │                                │
           ▼                                ▼
┌──────────────────┐          ┌─────────────────────────────────┐
│  EDA (eda.py)   │          │   Non-Convex Optimization       │
│  Plotly charts  │          │   optimizer.py                  │
└──────────────────┘         │   • AgroObjective (MLP surrog.) │
                              │   • PSO (custom)                │
                              │   • GA (custom SBX + PM)        │
                              │   • DE (scipy best1bin)         │
                              └────────────┬────────────────────┘
                                           │
                                           ▼
                              ┌─────────────────────────────────┐
                              │  Multi-run Comparison (5×)      │
                              │  viz_optimization.py            │
                              │  → CSV / JSON reports           │
                              └────────────┬────────────────────┘
                                           │
                                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                    STREAMLIT DASHBOARD (app.py)                 │
│  Overview │ Analytics │ Yield Pred │ Crop Rec │ Fertilizer      │
│  Optimization │ Algorithm Comparison │ Reports                  │
└─────────────────────────────────────────────────────────────────┘
```

## Optimization Workflow

```
User inputs: crop, W_max, N_max, P_max, K_max, budget, λ
                    │
                    ▼
         AgroObjective created
         (loads MLP surrogate)
                    │
        ┌───────────┼───────────┐
        │           │           │
        ▼           ▼           ▼
      PSO          GA           DE
   30 particles  50 individuals  30×4 pop
   50 iters      50 generations  50 iters
   Linear ω      SBX + PM       best1bin
        │           │           │
        └───────────┼───────────┘
                    │
         best_x = [w*, N*, P*, K*]
                    │
                    ▼
         J* = Ŷ(x*) − λ·C(x*)
         Report: yield, cost, NPK, water
```

## Mathematical Formulation Summary

| Symbol | Meaning |
|---|---|
| x₁ | Irrigation water (mm) |
| x₂ | Nitrogen fertilizer (kg/ha) |
| x₃ | Phosphorus fertilizer (kg/ha) |
| x₄ | Potassium fertilizer (kg/ha) |
| Ŷ(x) | MLP-predicted crop yield (kg/ha) |
| C(x) | Resource cost (₹) |
| λ | Cost trade-off parameter (default 0.01) |
| B | Agricultural budget (₹) |

**Objective:** max J(x) = Ŷ(x) − λ·C(x)

**Subject to:** 0 ≤ xᵢ ≤ xᵢ_max for i = 1,2,3,4 and C(x) ≤ B
"""

if __name__ == "__main__":
    out = "outputs/reports/architecture.md"
    import os; os.makedirs("outputs/reports", exist_ok=True)
    with open(out, "w") as f:
        f.write(ARCHITECTURE_MD)
    print(f"Architecture doc saved → {out}")
