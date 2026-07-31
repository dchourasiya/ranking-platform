# Two-Stage Recommendation & Ranking Platform

An end-to-end, production-style Machine Learning Engineering project for personalized recommendation and ranking.

## Project Goal

Build a scalable recommendation platform that retrieves relevant candidates from a large item catalog and ranks them to generate personalized Top-N recommendations.

## High-Level Architecture

Data Sources
→ Bronze Layer
→ Silver Layer
→ Gold Layer
→ Feature Engineering
→ Candidate Retrieval
→ FAISS
→ LightGBM Ranking
→ MLflow
→ FastAPI
→ Docker
→ Dashboard
→ Monitoring
→ Automated Retraining

## Technology Stack

- Python
- SQL
- DuckDB
- dbt
- PySpark
- Databricks
- Delta Lake
- Pandera
- PyTorch
- FAISS
- LightGBM
- Feast
- Redis
- MLflow
- FastAPI
- Docker
- Streamlit
- Evidently
- Prometheus
- Grafana
- Dagster
- GitHub Actions
- Terraform

## Project Status

🚧 Currently under active development.

The project is being implemented incrementally, beginning with data ingestion and the Bronze/Silver/Gold data architecture.

## Major Components

1. Data ingestion and validation
2. Bronze/Silver/Gold data pipeline
3. Advanced SQL analytics
4. Point-in-time-correct feature engineering
5. Two-tower candidate retrieval
6. FAISS vector search
7. LightGBM ranking
8. MLflow experiment tracking
9. Feature store
10. REST API serving
11. Docker containerization
12. Interactive dashboard
13. Model and data monitoring
14. Automated retraining
15. Pipeline orchestration
16. CI/CD
17. Cloud infrastructure
18. Large-scale processing
19. Bias-aware/off-policy evaluation

## Dataset

Primary development dataset: MovieLens 32M.

Additional datasets will be used for large-scale pipeline testing and advanced recommendation-system evaluation.

## Disclaimer

This repository is a portfolio implementation designed to demonstrate production-oriented ML engineering concepts. Performance and scale claims will only be reported when they have been directly measured and reproduced.
