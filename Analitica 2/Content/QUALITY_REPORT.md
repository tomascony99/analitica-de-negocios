# QUALITY_REPORT – generado 2025-10-27 13:25:49

### 1) Integridad referencial FKs
**PASÓ**
Huérfanas: 0

### 2) Unicidad PK en customers
**PASÓ**
Duplicados: 0

### 2) Unicidad PK en policies
**PASÓ**
Duplicados: 0

### 2) Unicidad PK en claims
**PASÓ**
Duplicados: 0

### 2) Unicidad PK en unsuccessful_claims
**PASÓ**
Duplicados: 0

### 2) Unicidad PK en payments
**PASÓ**
Duplicados: 0

### 2) Unicidad PK en fraud_identification
**PASÓ**
Duplicados: 0

### 3) policies.effective_from < effective_to
**PASÓ**
Inconsistentes: 0

### 4) claims.accident_date dentro de póliza
**PASÓ**
Violaciones: 0

### 5) report_date ≥ accident_date
**PASÓ**
Violaciones: 0

### 6) close_date ≥ report_date o NULL
**PASÓ**
Violaciones: 0

### 7) claims.close_date dentro de ventana o NaT
**PASÓ**
Fuera de ventana: 0

### 8) unsuccessful.decision_date ≥ t0
**PASÓ**
Violaciones: 0

### 9) payments.payment_date ≥ t0
**PASÓ**
Violaciones: 0

### 10) fraud_identification.check_date ≥ t0
**PASÓ**
Violaciones: 0

### 11) injury_type sólo en Injury
**PASÓ**
Non-Injury en NaN OK: True | Injury sin NaN y en ['Fracture', 'MissingInjury', 'Other', 'SoftTissue'] OK: True

