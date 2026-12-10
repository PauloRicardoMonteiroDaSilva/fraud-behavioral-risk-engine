# Fraud Behavioral Risk Engine

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![Security](https://img.shields.io/badge/SAST-Bandit%20Passed-success)
![DataScience](https://img.shields.io/badge/Validation-Out--of--Time%20%7C%20PR--AUC-critical)

Motor de detecção de fraudes transacionais e *Account Takeover* (ATO) projetado para ambientes com desbalanceamento extremo (menor que 1% de fraude), combinando engenharia de atributos comportamentais causais (*point-in-time*), validação cronológica *Out-of-Time* e calibração de limiar orientada a custo financeiro.

---

## Arquitetura do Motor

```mermaid
flowchart LR
    A[Transação + Histórico] --> B[Deduplicação & Sanitização]
    B --> C[Feature Store Causal Point-in-Time]
    C --> D[HistGradientBoosting Balanced]
    E[(Artefato .joblib)] -.->|Validação SHA-256| D
    D --> F[Motor de Decisão & Custo]
    F -->|APPROVE / STEP_UP_MFA / BLOCK| G[Resposta API]
    F -->|Log Estruturado + HMAC-SHA256| H[Auditoria LGPD]