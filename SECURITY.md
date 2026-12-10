# Política de Segurança

## Controles Implementados
1. **Zero Data Leakage & Integridade Causal:** Atributos comportamentais são computados estritamente sobre eventos anteriores (`t_j < t_i`), prevenindo contaminação temporal.
2. **Prevenção de Replay e Duplicidade:** Deduplicação de transações por `tx_id` antes da agregação de janelas de velocidade.
3. **Privacidade Financeira (LGPD & CWE-117):** Identificadores de conta (`account_id`) são pseudonimizados via HMAC-SHA256 antes de qualquer emissão em logs estruturados.
4. **CWE-502 (Desserialização Verificada):** Carregamento de modelos `.joblib` condicionado à validação prévia do digest SHA-256.