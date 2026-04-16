# Trabajo Práctico — Construcción de una ABT para Análisis de Fraude en Seguros

**Propósito del TP.** En este trabajo nos ponemos en el rol de un equipo de analítica de una aseguradora de automotores.

Vas a construir, paso a paso, un flujo reproducible para detectar fraude a nivel reclamo en un mini Data Warehouse de seguros de automotor.

El objetivo no es “ganar” con el mejor algoritmo, sino construir correctamente una **ABT (Analytical Base Table)** para luego entrenar un modelo básico de detección de fraude en siniestros. La evaluación se focaliza en: (a) uniones entre tablas, (b) variables derivadas útiles y (c) **control explícito de leakage**

El resultado final será una **ABT (Analytical Base Table)** con una fila por *claim_id*, un *target binario de fraude* definido después del reporte del siniestro, un conjunto de features válidas “as-of t0” (sin mirar el futuro) y un informe breve con lo realizado.

*El valor de este ejercicio radica en que, en la práctica, la mayor parte del esfuerzo de un proyecto de machine learning no está en elegir el algoritmo, sino en armar bien los datos: entenderlos, cruzarlos, derivar nuevas variables, asegurar la calidad y sobre todo evitar usar información que no estaría disponible en el momento real de la predicción.*

**Dataset base (CSV):** `customers`, `policies`, `claims`, `unsuccessful_claims`, `payments`, `fraud_identification` (Argentina, 2021-01-01 a 2025-06-30).  
**Definición clave:** para cada reclamo, **t0 = `claims.report_date`**. Todo lo que uses como *feature* debe ser **conocido estrictamente antes de t0**.

> ⚠️ **Aviso importante:** Los datos provistos fueron generados de forma **sintética** con el siguiente prompt específico en ChatGPT. No corresponden a información real de clientes ni siniestros. El objetivo es exclusivamente académico y de práctica.


## Entidades y relaciones: el mapa mental del DW (leer README)

Imaginemos el viaje de un asegurado:

* **customers**: dónde nace la relación (cliente, datos demográficos y antigüedad).
* **policies**: pólizas asociadas a ese cliente y su vehículo.
* **claims**: el siniestro (hecho, denuncia, cierre).
* **unsuccessful\_claims**: decisiones que rechazan el siniestro (con o sin sospecha de fraude).
* **payments**: pagos (parciales, finales) y **recoveries** (recuperos por fraude, subrogación).
* **fraud\_identification**: bitácora de investigación (S.I.U., peritos, fuentes externas) con estados.

Las claves:

* `customers.customer_id` ←→ `policies.customer_id`, `claims.customer_id`
* `policies.policy_id` ←→ `claims.policy_id`
* `claims.claim_id` ←→ `unsuccessful_claims.claim_id`, `payments.claim_id`, `fraud_identification.claim_id`

## Script generador de los datos Simulados


```python
# -*- coding: utf-8 -*- descarga de datos
# Mini Data Warehouse sintético de seguros de automotor
# - Período: 2024-01 .. 2025-08
# - Reclamos balanceados por mes (casi parejos, con leve variación)
# - Fraude calibrado por mes de report_date sólo en cerrados (sigmoid + Bernoulli)
# - Señales post-t0 dentro de 90 días (no usar como features)
# - injury_type sólo para claim_type == "Injury" (resto NaN)
# - Calidad: fechas dentro de ventana, accidente dentro de póliza, FK/PK ok
# - Cierres > END_DATE -> reclamo abierto (NaT)
# <editor-fold>

import os, io, random, hashlib, zipfile
from datetime import datetime
import numpy as np
import pandas
import pandas as pd

# ============================
# Semillas y constantes
# ============================
np.random.seed(2025)
rng = np.random.default_rng(2025)
random.seed(2025)

OUT_DIR = "Content"
ZIP_PATH = "auto_ins_dw_synth.zip"

START_DATE = pd.Timestamp("2024-01-01")
END_DATE   = pd.Timestamp("2025-08-31")
REF_AGE_DATE = END_DATE
WINDOW_DAYS = 90

# ============================
# Escalas
# ============================
N_CUSTOMERS = 50_000
N_POLICIES  = 60_000
N_CLAIMS    = 80_000
UNSUCCESSFUL_MIN, UNSUCCESSFUL_MAX = 15_000, 25_000
N_PAYMENTS_TARGET_BASE = 150_000
N_FI_EVENTS_TARGET     = 100_000

# ============================
# Metas % fraude mensual (objetivo alrededor del cual calibramos)
# ============================
MONTH_TARGETS = {
    "2024-01": 0.12, "2024-02": 0.13, "2024-03": 0.14, "2024-04": 0.15,
    "2024-05": 0.08, "2024-06": 0.09, "2024-07": 0.11, "2024-08": 0.10,
    "2024-09": 0.08, "2024-10": 0.09, "2024-11": 0.10, "2024-12": 0.095,
    "2025-01": 0.09, "2025-02": 0.085, "2025-03": 0.10, "2025-04": 0.095,
    "2025-05": 0.10, "2025-06": 0.11, "2025-07": 0.12, "2025-08": 0.10
}
DEFAULT_MONTH_RATE = 0.09
SHORT_LAG_MONTHS = set([m for m in MONTH_TARGETS.keys() if m >= "2025-04"])

# ============================
# Helpers
# ============================
def ensure_dir(d): os.makedirs(d, exist_ok=True)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def rand_dates_uniform(start_ts, end_ts, n):
    start_arr = np.array(start_ts, dtype="datetime64[D]")
    end_arr   = np.array(end_ts,   dtype="datetime64[D]")
    if start_arr.shape == ():
        start_days = np.full(n, start_arr.astype("int64"), dtype="int64")
    else:
        start_days = start_arr.astype("int64")
        if start_days.shape[0] != n:
            start_days = np.broadcast_to(start_days, (n,))
    if end_arr.shape == ():
        end_days = np.full(n, end_arr.astype("int64"), dtype="int64")
    else:
        end_days = end_arr.astype("int64")
        if end_days.shape[0] != n:
            end_days = np.broadcast_to(end_days, (n,))
    span = np.maximum(0, end_days - start_days)
    offs = rng.integers(0, span + 1, size=n)
    days = start_days + offs
    return days.astype("datetime64[D]").astype("datetime64[ns]")

def clip_dates(dates, start_ts=START_DATE, end_ts=END_DATE):
    x = pd.to_datetime(dates)
    # Escalar o serie
    if isinstance(x, pd.Timestamp):
        if x < start_ts: x = start_ts
        if x > end_ts:   x = end_ts
        return x
    x = x.where(x >= start_ts, start_ts)
    x = x.where(x <= end_ts, end_ts)
    return x

def sample_with_probs(arr, probs, size):
    return rng.choice(arr, size=size, replace=True, p=probs)

def triangular_int(low, mode, high, size):
    return rng.triangular(low, mode, high, size=size).astype(int)

def pick_unique_ids(prefix, n, width=7):
    return [f"{prefix}{i:0{width}d}" for i in range(1, n+1)]

def month_str(arr) -> np.ndarray:
    s = pd.to_datetime(pd.Series(arr))
    return s.dt.to_period('M').astype(str).to_numpy()

def sample_lag_within90(report_dates: np.ndarray, ym_labels: np.ndarray) -> np.ndarray:
    out = np.empty(len(report_dates), dtype=int)
    for i, ym in enumerate(ym_labels):
        if ym in SHORT_LAG_MONTHS:
            lo, hi = 1, min(60, WINDOW_DAYS)
        else:
            lo, hi = 5, WINDOW_DAYS
        out[i] = rng.integers(lo, hi+1)
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def calibrate_month_probs(scores, target_rate, max_iter=40):
    """Busca un b (shift) para que mean(sigmoid(scores+b)) ~= target_rate."""
    if len(scores) == 0:
        return np.array([])
    lo, hi = -6.0, 6.0
    b = 0.0
    for _ in range(max_iter):
        p = sigmoid(scores + b)
        m = p.mean()
        if abs(m - target_rate) < 1e-4:
            return p
        if m < target_rate:
            lo = b
            b = (b + hi) / 2
        else:
            hi = b
            b = (b + lo) / 2
    return sigmoid(scores + b)

# ============================
# Geografía AR
# ============================
provinces_regions = {
    "Buenos Aires": "AMBA", "CABA": "AMBA",
    "Córdoba": "Centro", "Santa Fe": "Centro", "Entre Ríos": "Centro", "La Pampa": "Centro",
    "Mendoza": "Cuyo", "San Juan": "Cuyo", "San Luis": "Cuyo",
    "Tucumán": "NOA", "Salta": "NOA", "Jujuy": "NOA", "Santiago del Estero": "NOA",
    "Catamarca": "NOA", "La Rioja": "NOA",
    "Chaco": "NEA", "Corrientes": "NEA", "Misiones": "NEA", "Formosa": "NEA",
    "Neuquén": "Patagonia", "Río Negro": "Patagonia", "Chubut": "Patagonia",
    "Santa Cruz": "Patagonia", "Tierra del Fuego": "Patagonia"
}
provinces = list(provinces_regions.keys())
region_risk = {"AMBA": 1.15, "Centro": 1.00, "Cuyo": 1.03, "NOA": 1.07, "NEA": 1.05, "Patagonia": 1.10}

cities_by_prov = {
    "Buenos Aires": ["La Plata","Mar del Plata","Bahía Blanca","Tandil","Pergamino"],
    "CABA": ["CABA"],
    "Córdoba": ["Córdoba","Villa Carlos Paz","Río Cuarto","Villa María"],
    "Santa Fe": ["Rosario","Santa Fe","Rafaela","Venado Tuerto"],
    "Entre Ríos": ["Paraná","Concordia"],
    "La Pampa": ["Santa Rosa","General Pico"],
    "Mendoza": ["Mendoza","San Rafael","Godoy Cruz"],
    "San Juan": ["San Juan","Rawson"],
    "San Luis": ["San Luis","Villa Mercedes"],
    "Tucumán": ["San Miguel de Tucumán","Yerba Buena"],
    "Salta": ["Salta","Tartagal"],
    "Jujuy": ["San Salvador de Jujuy","Palpalá"],
    "Santiago del Estero": ["Santiago del Estero","La Banda"],
    "Catamarca": ["San Fernando del Valle de Catamarca"],
    "La Rioja": ["La Rioja","Chilecito"],
    "Chaco": ["Resistencia","Roque Sáenz Peña"],
    "Corrientes": ["Corrientes","Goya"],
    "Misiones": ["Posadas","Eldorado"],
    "Formosa": ["Formosa","Clorinda"],
    "Neuquén": ["Neuquén","San Martín de los Andes"],
    "Río Negro": ["Viedma","Bariloche"],
    "Chubut": ["Comodoro Rivadavia","Trelew"],
    "Santa Cruz": ["Río Gallegos","Caleta Olivia"],
    "Tierra del Fuego": ["Ushuaia","Río Grande"],
}

# ============================
# 1) Customers
# ============================
ensure_dir(OUT_DIR)

customer_ids = pick_unique_ids("C", N_CUSTOMERS, width=7)
dni_pool_low, dni_pool_high = 20_000_000, 99_999_999
national_ids = rng.choice(np.arange(dni_pool_low, dni_pool_high+1, dtype=np.int64), size=N_CUSTOMERS, replace=False)

genders = sample_with_probs(np.array(["F","M"]), [0.5,0.5], N_CUSTOMERS)

ages = rng.integers(18, 86, size=N_CUSTOMERS)
true_birth_base = REF_AGE_DATE - pd.to_timedelta(ages * 365, unit="D")
true_birth_shift = rng.integers(0, 365, size=N_CUSTOMERS)
true_birth_date = (true_birth_base - pd.to_timedelta(true_birth_shift, unit="D")).astype("datetime64[ns]")

birth_date_oper = rand_dates_uniform(START_DATE, END_DATE, N_CUSTOMERS)

cust_provs = rng.choice(provinces, size=N_CUSTOMERS, replace=True)
cust_cities = np.array([rng.choice(cities_by_prov.get(p, ["Capital"])) for p in cust_provs])

income_bands = np.array(["Low","Medium","High","VeryHigh"])
income_probs = np.array([0.30, 0.45, 0.20, 0.05])
income_band = sample_with_probs(income_bands, income_probs, N_CUSTOMERS)
mask_income_na = rng.random(N_CUSTOMERS) < 0.05
income_band = pd.Series(income_band).mask(mask_income_na).astype("object").to_numpy()

first_policy_date = rand_dates_uniform(START_DATE, END_DATE - pd.Timedelta(days=30), N_CUSTOMERS)

age_years = ((END_DATE - pd.to_datetime(true_birth_date)).days / 365.25)

customers = pd.DataFrame({
    "customer_id": customer_ids,
    "national_id": national_ids.astype(str),
    "gender": genders,
    "birth_date": birth_date_oper,
    "true_birth_date": true_birth_date,
    "age_years": age_years.round(2),
    "city": pd.Series(cust_cities).mask(rng.random(N_CUSTOMERS) < 0.02),
    "province": cust_provs,
    "income_band": income_band,
    "first_policy_date": first_policy_date
})

# ============================
# 2) Policies
# ============================
policy_ids = pick_unique_ids("P", N_POLICIES, width=7)
policy_customer = rng.choice(customers["customer_id"].to_numpy(), size=N_POLICIES, replace=True)

cust_df_key = customers.set_index("customer_id")
cust_first = cust_df_key["first_policy_date"].to_dict()
cust_region_map = (cust_df_key.apply(lambda r: provinces_regions.get(r["province"], "Centro"), axis=1)).to_dict()

vehicle_brands_models = {
    "Toyota": ["Corolla","Hilux","Etios","Yaris"],
    "Volkswagen": ["Gol","Polo","Amarok","Vento"],
    "Chevrolet": ["Onix","Cruze","Tracker","S10"],
    "Ford": ["Focus","Ranger","Fiesta","Kuga"],
    "Renault": ["Sandero","Kangoo","Logan","Duster"],
    "Peugeot": ["208","308","2008","Partner"],
    "Fiat": ["Cronos","Argo","Strada","Toro"],
    "Nissan": ["Versa","Frontier","Kicks","Sentra"],
    "Honda": ["Civic","Fit","HR-V","CR-V"],
    "Citroën": ["C3","C4","Berlingo","C-Elysée"]
}
brand_list = list(vehicle_brands_models.keys())

veh_years = np.clip(triangular_int(1995, 2018, 2025, N_POLICIES), 1995, 2025)

coverage_types = np.array(["Terceros","TercerosPlus","TodoRiesgo"])
coverage_probs = np.array([0.5, 0.3, 0.2])
channels = np.array(["Agente","Web","Broker"])
channel_probs = np.array([0.6, 0.25, 0.15])

policy_brand = rng.choice(brand_list, size=N_POLICIES, replace=True)
policy_model = np.array([rng.choice(vehicle_brands_models[b]) for b in policy_brand])
policy_region = np.array([cust_region_map[cid] for cid in policy_customer])

min_from_per_row = np.array([cust_first[cid] for cid in policy_customer], dtype="datetime64[ns]")
effective_from = rand_dates_uniform(min_from_per_row, END_DATE - pd.Timedelta(days=30), N_POLICIES)
dur_days = rng.integers(180, 366, size=N_POLICIES)
effective_to = clip_dates(effective_from + pd.to_timedelta(dur_days, unit="D"), START_DATE + pd.Timedelta(days=1), END_DATE)

coverage = sample_with_probs(coverage_types, coverage_probs, N_POLICIES)
channel = sample_with_probs(channels, channel_probs, N_POLICIES)

base_cov = {"Terceros": 120_000, "TercerosPlus": 200_000, "TodoRiesgo": 350_000}
year_factor = np.clip(1.0 + 0.01 * (veh_years - 2005), 0.70, 1.50)
region_mult = np.array([region_risk[r] for r in policy_region])
brand_adj = rng.normal(1.0, 0.05, size=N_POLICIES)
noise = np.exp(rng.normal(0, 0.20, size=N_POLICIES))
premium_annual = np.array([base_cov[c] for c in coverage]) * year_factor * region_mult * brand_adj * noise
premium_annual = np.maximum(10_000, premium_annual).round(2)

policies = pd.DataFrame({
    "policy_id": policy_ids,
    "customer_id": policy_customer,
    "vehicle_brand": policy_brand,
    "vehicle_model": policy_model,
    "vehicle_year": veh_years,
    "effective_from": effective_from,
    "effective_to": effective_to,
    "coverage_type": coverage,
    "premium_annual": premium_annual,
    "channel": channel,
    "region": policy_region
})

# ============================
# 3) Claims — distribución BALANCEADA por mes + reglas de fechas
# ============================
claim_ids = pick_unique_ids("CL", N_CLAIMS, width=7)
claim_policy = rng.choice(policies["policy_id"].to_numpy(), size=N_CLAIMS, replace=True)

pol_key = policies.set_index("policy_id")
claim_customer = pol_key.loc[claim_policy, "customer_id"].to_numpy()
pol_from = pol_key.loc[claim_policy, "effective_from"].to_numpy().astype("datetime64[ns]")
pol_to   = pol_key.loc[claim_policy, "effective_to"].to_numpy().astype("datetime64[ns]")
pol_region = pol_key.loc[claim_policy, "region"].to_numpy()
pol_premium = pol_key.loc[claim_policy, "premium_annual"].to_numpy()
pol_year = pol_key.loc[claim_policy, "vehicle_year"].to_numpy()

# --- Índice mensual global
months = pd.period_range(START_DATE, END_DATE, freq="M")   # PeriodIndex
n_months = len(months)

# --- Objetivo de reclamos por mes: casi uniforme con leve variación (Dirichlet)
alpha = np.full(n_months, 50.0)                            # varianza baja => casi parejo
probs = rng.dirichlet(alpha)
target_counts = np.floor(probs * N_CLAIMS).astype(int)
# Ajuste para sumar exactamente N_CLAIMS
diff = N_CLAIMS - target_counts.sum()
if diff > 0:
    # asigna +1 a los diff meses con menor cuenta
    add_idx = np.argsort(target_counts)[:diff]
    target_counts[add_idx] += 1
elif diff < 0:
    # resta 1 a los -diff meses con mayor cuenta
    sub_idx = np.argsort(target_counts)[-(-diff):]
    target_counts[sub_idx] -= 1
assert target_counts.sum() == N_CLAIMS

# --- Meses elegibles por claim (por vigencia mes a mes)
start_year, start_month = months[0].year, months[0].month
s_from = pd.DatetimeIndex(pol_from)
s_to   = pd.DatetimeIndex(pol_to)

month_st_idx = (s_from.year - start_year) * 12 + (s_from.month - start_month)
month_en_idx = (s_to.year   - start_year) * 12 + (s_to.month   - start_month)
month_st_idx = np.clip(month_st_idx.astype(int), 0, n_months - 1)
month_en_idx = np.clip(month_en_idx.astype(int), 0, n_months - 1)

# --- Asignación balanceada con cupo por mes
quota   = target_counts.copy()
loads   = np.zeros(n_months, dtype=int)
assign  = np.full(N_CLAIMS, -1, dtype=int)

for i in rng.permutation(N_CLAIMS):
    a = int(min(month_st_idx[i], month_en_idx[i]))
    b = int(max(month_st_idx[i], month_en_idx[i]))
    eligible = np.arange(a, b + 1)
    with_quota = eligible[quota[eligible] > 0]
    if with_quota.size > 0:
        # proporcional al cupo disponible (favorece los meses con menos asignaciones)
        probs = quota[with_quota] / quota[with_quota].sum()
        j = int(rng.choice(with_quota, p=probs))
    else:
        # sin cupo: ir al elegible con menor carga actual
        curr_loads = loads[eligible]
        j = int(eligible[np.argmin(curr_loads)])
    assign[i] = j
    quota[j] -= 1
    loads[j] += 1

assert (assign >= 0).all(), "Asignación de meses fallida"

# --- report_date aleatorio dentro del mes asignado y vigencia día a día
report_dates = np.empty(N_CLAIMS, dtype="datetime64[ns]")
for i, j in enumerate(assign):
    m_start = months[j].to_timestamp()
    m_end   = (months[j] + 1).to_timestamp() - pd.Timedelta(days=1)
    lb = max(pd.Timestamp(pol_from[i]), m_start, START_DATE)
    ub = min(pd.Timestamp(pol_to[i]),   m_end,   END_DATE)
    if lb > ub:
        # fallback seguro en borde
        lb = min(max(pd.Timestamp(pol_from[i]), m_start), END_DATE)
        ub = lb
    report_dates[i] = rand_dates_uniform(lb, ub, 1)[0]

# --- accident_date dentro de póliza y <= report_date
accident_dates = np.empty(N_CLAIMS, dtype="datetime64[ns]")
for i in range(N_CLAIMS):
    lb = max(pd.Timestamp(pol_from[i]), START_DATE)
    ub = min(pd.Timestamp(report_dates[i]), pd.Timestamp(pol_to[i]))
    if lb > ub:
        accident_dates[i] = report_dates[i]
    else:
        accident_dates[i] = rand_dates_uniform(lb, ub, 1)[0]

# --- close_date con lags acotados cerca del final para no salir de ventana
rep_month_str = month_str(report_dates)
close_lag = np.empty(N_CLAIMS, dtype=int)
for i, ym in enumerate(rep_month_str):
    if ym >= "2025-08":
        close_lag[i] = rng.integers(5, 16)
    elif ym >= "2025-07":
        close_lag[i] = rng.integers(5, 26)
    elif ym >= "2025-06":
        close_lag[i] = rng.integers(5, 46)
    else:
        close_lag[i] = rng.integers(5, 75)

raw_close = pd.to_datetime(report_dates) + pd.to_timedelta(close_lag, unit="D")
close_date = clip_dates(raw_close)
# Si el clip los hubiera empujado a END_DATE por exceder ventana, marcamos abierto
close_date = close_date.where(raw_close <= END_DATE, pd.NaT)

# Abrimos adicionalmente ~15% de forma homogénea
is_open_extra = rng.random(N_CLAIMS) < 0.15
close_date = pd.Series(close_date).mask(is_open_extra).astype("datetime64[ns]")

# --- tipos / injury
claim_types = np.array(["Collision","Theft","Injury","Glass","Other"])
claim_probs = np.array([0.45, 0.15, 0.20, 0.12, 0.08])
claim_type = sample_with_probs(claim_types, claim_probs, N_CLAIMS)

injury = np.full(N_CLAIMS, np.nan, dtype=object)
mask_injury = (claim_type == "Injury")
injury_options = np.array(["SoftTissue","Fracture","Other","MissingInjury"])
injury_probs   = np.array([0.55, 0.15, 0.20, 0.10])
if mask_injury.any():
    injury[mask_injury] = rng.choice(injury_options, size=mask_injury.sum(), p=injury_probs)

# --- región y montos
acc_region = np.where(rng.random(N_CLAIMS) < 0.80,
                      pol_region,
                      rng.choice(list(region_risk.keys()), size=N_CLAIMS))

type_base_mu_sigma = {
    "Collision": (11.3, 0.6),
    "Theft":     (11.8, 0.5),
    "Injury":    (11.6, 0.7),
    "Glass":     (10.2, 0.5),
    "Other":     (11.0, 0.7)
}
mus    = np.array([type_base_mu_sigma[t][0] for t in claim_type])
sigmas = np.array([type_base_mu_sigma[t][1] for t in claim_type])
year_adj   = np.clip(1.0 + 0.01 * (pol_year - 2005), 0.7, 1.5)
region_adj = np.array([region_risk[r] for r in acc_region])
claimed_amount = np.exp(rng.normal(mus, sigmas)) * year_adj * region_adj
mask_out = rng.random(N_CLAIMS) < 0.015
claimed_amount[mask_out] *= rng.uniform(3.0, 8.0, size=mask_out.sum())
claimed_amount = np.maximum(5_000, claimed_amount).round(2)

claims = pd.DataFrame({
    "claim_id": claim_ids,
    "policy_id": claim_policy,
    "customer_id": claim_customer,
    "accident_date": accident_dates,
    "report_date": report_dates,
    "close_date": close_date.values,
    "claim_type": claim_type,
    "injury_type": injury,
    "accident_region": acc_region,
    "claimed_amount": claimed_amount
})

# ============================
# 4) Riesgo y fraude (calibrado por mes sobre CERRADOS)
# ============================
ratio = claims["claimed_amount"].to_numpy() / np.maximum(1.0, pol_premium)
ratio = np.clip(ratio, 0, np.nanpercentile(ratio, 99))
ratio = (ratio - np.nanmean(ratio)) / (np.nanstd(ratio) + 1e-9)

soft_ind = (claims["injury_type"].values == "SoftTissue").astype(float)
reg_risk = np.array([region_risk.get(r, 1.0) if pd.notna(r) else 1.0 for r in claims["accident_region"].values])
reg_risk = (reg_risk - reg_risk.mean()) / (reg_risk.std() + 1e-9)

veh_age = (pd.to_datetime(claims["report_date"]).dt.year.to_numpy() - pol_year).clip(0, 50)
veh_age = (veh_age - veh_age.mean()) / (veh_age.std() + 1e-9)

tmp = claims[["customer_id","report_date"]].copy().sort_values(["customer_id","report_date"])
tmp["one"] = 1
prev_counts = tmp.groupby("customer_id")["one"].cumsum() - 1
prev_counts = prev_counts.reindex(claims.index).fillna(0).to_numpy()
prev_counts = (prev_counts - prev_counts.mean()) / (prev_counts.std() + 1e-9)

noise = rng.normal(0, 0.8, size=N_CLAIMS)
base_score = 1.2*ratio + 0.6*soft_ind + 0.3*reg_risk + 0.2*prev_counts + 0.15*veh_age + noise

rep_month = month_str(claims["report_date"].values)
closed_mask = claims["close_date"].notna().to_numpy()
fraud_flag = np.zeros(N_CLAIMS, dtype=int)

for ym in pd.unique(rep_month):
    idx = np.where((rep_month == ym) & closed_mask)[0]
    if len(idx) == 0:
        continue
    target = MONTH_TARGETS.get(ym, DEFAULT_MONTH_RATE)
    # Leve ruido al objetivo para evitar "clavado" exacto
    target = float(np.clip(rng.normal(target, 0.005), 0.02, 0.30))
    probs = calibrate_month_probs(base_score[idx], target)
    fraud_flag[idx] = rng.binomial(1, probs).astype(int)

# Garantizar ≥1 fraude por mes con cerrados
for ym in pd.unique(rep_month):
    idx = np.where((rep_month == ym) & closed_mask)[0]
    if len(idx) > 0 and fraud_flag[idx].sum() == 0:
        j = rng.choice(idx, size=1)[0]
        fraud_flag[j] = 1

claims["fraud_flag"] = fraud_flag

# ============================
# 5) Señales post-t0 (≤ 90 días) — unicidad unsuccessful
# ============================
claim_map_t0 = claims.set_index("claim_id")["report_date"].to_dict()

def post_date_near_t0(t0):
    ym = month_str([t0])[0]
    lag = sample_lag_within90(np.array([t0]), np.array([ym]))[0]
    return clip_dates(t0 + pd.to_timedelta(lag, unit="D"))

# unsuccessful: a lo sumo 1 por claim
p_uns_pos, p_uns_neg = 0.45, 0.10
uns_by_claim = {}

for _, row in claims.iterrows():
    prob = p_uns_pos if row["fraud_flag"] == 1 else p_uns_neg
    if rng.random() < prob:
        cid = row["claim_id"]
        if cid not in uns_by_claim:
            dec_date = post_date_near_t0(row["report_date"])
            reason = "SuspectedFraud" if (row["fraud_flag"]==1 and rng.random()<0.7) else rng.choice(
                ["InsufficientEvidence","NoCoverage","DocumentationMissing"]
            )
            uns_by_claim[cid] = {"claim_id": cid, "decision_date": dec_date, "reason": reason, "notes": None}
        else:
            if (row["fraud_flag"]==1) and (uns_by_claim[cid]["reason"] != "SuspectedFraud"):
                uns_by_claim[cid]["reason"] = "SuspectedFraud"

# completar a mínimo sin repetir claim_id
current_cids = set(uns_by_claim.keys())
if len(current_cids) < UNSUCCESSFUL_MIN:
    need = UNSUCCESSFUL_MIN - len(current_cids)
    all_cids = set(claims["claim_id"].tolist())
    remaining = np.array(sorted(list(all_cids - current_cids)))
    if len(remaining) > 0:
        chosen = rng.choice(remaining, size=min(need, len(remaining)), replace=False)
        for cid in chosen:
            t0 = claim_map_t0[cid]
            uns_by_claim[cid] = {"claim_id": cid, "decision_date": post_date_near_t0(t0),
                                 "reason": rng.choice(["InsufficientEvidence","NoCoverage","DocumentationMissing"]),
                                 "notes": None}

# recorte al máximo
if len(uns_by_claim) > UNSUCCESSFUL_MAX:
    keep_cids = set(rng.choice(np.array(list(uns_by_claim.keys())), size=UNSUCCESSFUL_MAX, replace=False))
    uns_by_claim = {k: v for k, v in uns_by_claim.items() if k in keep_cids}

unsuccessful_claims = pd.DataFrame(list(uns_by_claim.values()))
unsuccessful_claims.insert(0, "unsuccessful_id", pick_unique_ids("U", len(unsuccessful_claims), width=7))

# payments base
n_payments_base = N_PAYMENTS_TARGET_BASE
weights = (claims["claimed_amount"].to_numpy() + 1.0)
weights = weights / weights.sum()
pay_claim_ids = rng.choice(claims["claim_id"].to_numpy(), size=n_payments_base, replace=True, p=weights)

pay_report = claims.set_index("claim_id").loc[pay_claim_ids, "report_date"].to_numpy()
pay_ym = month_str(pay_report)
lag_pay = sample_lag_within90(pay_report, pay_ym)
payment_date = clip_dates(pd.to_datetime(pay_report) + pd.to_timedelta(lag_pay, unit="D")).to_numpy()

pay_types = rng.choice(np.array(["Partial","Final"]), size=n_payments_base, replace=True, p=[0.65,0.35])
pay_claimed = claims.set_index("claim_id").loc[pay_claim_ids, "claimed_amount"].to_numpy()
fractions = rng.uniform(0.05, 0.70, size=n_payments_base)
payment_amount = np.maximum(1000, (pay_claimed * fractions)).round(2)

payments_base = pd.DataFrame({
    "payment_id": [f"PAY{i:08d}" for i in range(1, n_payments_base + 1)],
    "claim_id": pay_claim_ids,
    "payment_date": payment_date,
    "payment_amount": payment_amount,
    "payment_type": pay_types,
    "recovery_reason": pd.Series([None]*n_payments_base, dtype="object")
})

# Recoveries por fraude (subset positivos)
pos_claims = claims.loc[claims["fraud_flag"]==1, "claim_id"].to_numpy()
n_recovery = max(1, int(0.25 * len(pos_claims)))
rec_ids = rng.choice(pos_claims, size=min(n_recovery, len(pos_claims)), replace=False)
rec_report = claims.set_index("claim_id").loc[rec_ids, "report_date"].to_numpy()
rec_ym = month_str(rec_report)
lag_rec = sample_lag_within90(rec_report, rec_ym)
rec_dates = clip_dates(pd.to_datetime(rec_report) + pd.to_timedelta(lag_rec, unit="D")).to_numpy()
rec_claimed = claims.set_index("claim_id").loc[rec_ids, "claimed_amount"].to_numpy()
rec_amount = np.maximum(1000, (rec_claimed * rng.uniform(0.1, 0.5, size=len(rec_ids)))).round(2)

next_pay_id = n_payments_base + 1
payments_recovery = pd.DataFrame({
    "payment_id": [f"PAY{i:08d}" for i in range(next_pay_id, next_pay_id + len(rec_ids))],
    "claim_id": rec_ids,
    "payment_date": rec_dates,
    "payment_amount": rec_amount,
    "payment_type": "Recovery",
    "recovery_reason": "Fraud"
})

payments = pd.concat([payments_base, payments_recovery], ignore_index=True)
payments.loc[payments["payment_type"] != "Recovery", "recovery_reason"] = None

# fraud_identification
base_fi_n = N_FI_EVENTS_TARGET
fi_claim_ids = rng.choice(claims["claim_id"].to_numpy(), size=base_fi_n, replace=True)
fi_report = claims.set_index("claim_id").loc[fi_claim_ids, "report_date"].to_numpy()
fi_ym = month_str(fi_report)
lag_fi = sample_lag_within90(fi_report, fi_ym)
fi_dates = clip_dates(pd.to_datetime(fi_report) + pd.to_timedelta(lag_fi, unit="D")).to_numpy()

fi_status_base = rng.choice(np.array(["UnderInvestigation","Cleared"]), size=base_fi_n, replace=True, p=[0.6, 0.4])
fi_source = rng.choice(np.array(["SIU","Adjuster","External"]), size=base_fi_n, replace=True, p=[0.5,0.35,0.15])

fraud_identification = pd.DataFrame({
    "fraud_event_id": [f"F{i:08d}" for i in range(1, base_fi_n + 1)],
    "claim_id": fi_claim_ids,
    "check_date": fi_dates,
    "status": fi_status_base,
    "source": fi_source,
    "notes": pd.Series([None]*base_fi_n, dtype="object")
})

susp_claims = claims.loc[claims["fraud_flag"]==1, "claim_id"].to_numpy()
n_extra = max(1, int(0.5 * len(susp_claims)))
extra_ids = rng.choice(susp_claims, size=min(n_extra,len(susp_claims)), replace=False)
extra_report = claims.set_index("claim_id").loc[extra_ids, "report_date"].to_numpy()
extra_ym = month_str(extra_report)
extra_lag = sample_lag_within90(extra_report, extra_ym)
extra_dates = clip_dates(pd.to_datetime(extra_report) + pd.to_timedelta(extra_lag, unit="D")).to_numpy()
extra_status = rng.choice(np.array(["SuspectedFraud","ConfirmedFraud"]), size=len(extra_ids), replace=True, p=[0.8,0.2])
start_fid = base_fi_n + 1
fi_extra = pd.DataFrame({
    "fraud_event_id": [f"F{i:08d}" for i in range(start_fid, start_fid + len(extra_ids))],
    "claim_id": extra_ids,
    "check_date": extra_dates,
    "status": extra_status,
    "source": rng.choice(np.array(["SIU","Adjuster","External"]), size=len(extra_ids), replace=True, p=[0.7,0.25,0.05]),
    "notes": pd.Series([None]*len(extra_ids), dtype="object")
})
fraud_identification = pd.concat([fraud_identification, fi_extra], ignore_index=True)

# ============================
# 6) Resumen mensual (cerrados y fraude)
# ============================
claims["rep_month"] = pd.to_datetime(claims["report_date"]).dt.to_period("M").astype(str)
closed = claims[claims["close_date"].notna()].copy()
monthly = (
    closed.groupby("rep_month")
    .agg(n_closed=("claim_id","size"),
         n_fraud=("fraud_flag","sum"))
    .reset_index()
)
monthly["rate"] = (monthly["n_fraud"] / monthly["n_closed"]).round(4)

# ============================
# 7) Guardar CSVs
# ============================
def save_csv(df, name):
    path = os.path.join(OUT_DIR, name)
    df.to_csv(path, index=False)

ensure_dir(OUT_DIR)
save_csv(customers, "customers.csv")
save_csv(policies, "policies.csv")
save_csv(claims.drop(columns=["rep_month"]), "claims.csv")
save_csv(unsuccessful_claims, "unsuccessful_claims.csv")
save_csv(payments, "payments.csv")
save_csv(fraud_identification, "fraud_identification.csv")
save_csv(monthly, "monthly_fraud_rates.csv")

# ============================
# 8) README.md con resumen
# ============================
readme = io.StringIO()
readme.write(f"# Mini Data Warehouse Sintético – Seguros (ARS)\n\n")
readme.write(f"- **Período:** {START_DATE.date()} a {END_DATE.date()}\n")
readme.write(f"- **Semilla:** 2025\n")
readme.write(f"- **Escala:** customers={len(customers):,}, policies={len(policies):,}, claims={len(claims):,}, unsuccessful={len(unsuccessful_claims):,}, payments={len(payments):,}, fraud_identification={len(fraud_identification):,}\n\n")
readme.write("## %Fraude mensual (sobre CERRADOS por mes de report_date)\n\n")
for _, r in monthly.sort_values("rep_month").iterrows():
    readme.write(f"- {r['rep_month']}: cerrados={int(r['n_closed'])}, fraude={int(r['n_fraud'])}, rate={r['rate']*100:.2f}%\n")
readme.write("\n> Nota: tasas calibradas por mes; últimos meses pueden subestimar por exposición incompleta.\n")
with open(os.path.join(OUT_DIR, "README.md"), "w", encoding="utf-8") as f:
    f.write(readme.getvalue())

# ============================
# 9) QUALITY_REPORT.md (checks)
# ============================
def rule_entry(title, passed, details):
    status = "PASÓ" if passed else "FALLÓ"
    return f"### {title}\n**{status}**\n{details}\n\n"

qr = io.StringIO()
qr.write(f"# QUALITY_REPORT – generado {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

cust_ids_set = set(customers["customer_id"])
pol_ids_set  = set(policies["policy_id"])
claim_ids_set= set(claims["claim_id"])

# FKs
fk1 = ~policies["customer_id"].isin(cust_ids_set)
fk2 = ~claims["customer_id"].isin(cust_ids_set)
fk3 = ~claims["policy_id"].isin(pol_ids_set)
fk4 = ~unsuccessful_claims["claim_id"].isin(claim_ids_set) if len(unsuccessful_claims)>0 else pd.Series([], dtype=bool)
fk5 = ~payments["claim_id"].isin(claim_ids_set) if len(payments)>0 else pd.Series([], dtype=bool)
fk6 = ~fraud_identification["claim_id"].isin(claim_ids_set) if len(fraud_identification)>0 else pd.Series([], dtype=bool)
fk_total_fail = int(fk1.sum()+fk2.sum()+fk3.sum()+fk4.sum()+fk5.sum()+fk6.sum())
qr.write(rule_entry("1) Integridad referencial FKs", fk_total_fail == 0, f"Huérfanas: {fk_total_fail}"))

# PKs
def check_pk_unique(df, cols, name):
    dup = df.duplicated(subset=cols, keep=False)
    return (~dup).all(), int(dup.sum())
for df, cols, name in [
    (customers, ["customer_id"], "customers"),
    (policies, ["policy_id"], "policies"),
    (claims, ["claim_id"], "claims"),
    (unsuccessful_claims, ["unsuccessful_id"], "unsuccessful_claims"),
    (payments, ["payment_id"], "payments"),
    (fraud_identification, ["fraud_event_id"], "fraud_identification"),
]:
    ok, cnt = check_pk_unique(df, cols, name)
    qr.write(rule_entry(f"2) Unicidad PK en {name}", ok, f"Duplicados: {cnt}"))

# Reglas temporales y de póliza
ok3 = (policies["effective_from"] < policies["effective_to"]).all()
qr.write(rule_entry("3) policies.effective_from < effective_to", bool(ok3), f"Inconsistentes: {int((~ok3).sum())}"))

pol_from_map = pol_key["effective_from"].to_dict()
pol_to_map   = pol_key["effective_to"].to_dict()
ad = pd.to_datetime(claims["accident_date"])
ok4 = ((ad >= claims["policy_id"].map(pol_from_map)) & (ad <= claims["policy_id"].map(pol_to_map))).all()
qr.write(rule_entry("4) claims.accident_date dentro de póliza", bool(ok4), f"Violaciones: {int((~ok4).sum())}"))

ok5 = (pd.to_datetime(claims["report_date"]) >= pd.to_datetime(claims["accident_date"])).all()
qr.write(rule_entry("5) report_date ≥ accident_date", bool(ok5), f"Violaciones: {int((~ok5).sum())}"))

ok6 = ((claims["close_date"].isna()) | (pd.to_datetime(claims["close_date"]) >= pd.to_datetime(claims["report_date"]))).all()
qr.write(rule_entry("6) close_date ≥ report_date o NULL", bool(ok6), f"Violaciones: {int((~ok6).sum())}"))

# Fechas dentro de ventana (o NaT)
in_win_close = (claims["close_date"].isna()) | ((pd.to_datetime(claims["close_date"]) >= START_DATE) & (pd.to_datetime(claims["close_date"]) <= END_DATE))
qr.write(rule_entry("7) claims.close_date dentro de ventana o NaT", bool(in_win_close.all()), f"Fuera de ventana: {int((~in_win_close).sum())}"))

# Señales ≥ t0
rep_map = claims.set_index("claim_id")["report_date"].to_dict()
ok8 = (unsuccessful_claims["decision_date"] >= unsuccessful_claims["claim_id"].map(rep_map)).all() if len(unsuccessful_claims)>0 else True
qr.write(rule_entry("8) unsuccessful.decision_date ≥ t0", bool(ok8), f"Violaciones: {0 if ok8 else 1}"))
ok9 = (payments["payment_date"] >= payments["claim_id"].map(rep_map)).all() if len(payments)>0 else True
qr.write(rule_entry("9) payments.payment_date ≥ t0", bool(ok9), f"Violaciones: {0 if ok9 else 1}"))
ok10 = (fraud_identification["check_date"] >= fraud_identification["claim_id"].map(rep_map)).all() if len(fraud_identification)>0 else True
qr.write(rule_entry("10) fraud_identification.check_date ≥ t0", bool(ok10), f"Violaciones: {0 if ok10 else 1}"))

# Regla injury_type
mask_non_injury = (claims["claim_type"] != "Injury")
ok11a = claims.loc[mask_non_injury, "injury_type"].isna().all() if mask_non_injury.any() else True
valid_inj = {"SoftTissue","Fracture","Other","MissingInjury"}
mask_injury = (claims["claim_type"] == "Injury")
inj_vals = set(pd.Series(claims.loc[mask_injury, "injury_type"].dropna().unique(), dtype=object))
ok11b = inj_vals.issubset(valid_inj) and claims.loc[mask_injury, "injury_type"].notna().all()
qr.write(rule_entry("11) injury_type sólo en Injury", bool(ok11a and ok11b),
                    f"Non-Injury en NaN OK: {ok11a} | Injury sin NaN y en {sorted(list(valid_inj))} OK: {ok11b}"))

with open(os.path.join(OUT_DIR, "QUALITY_REPORT.md"), "w", encoding="utf-8") as f:
    f.write(qr.getvalue())

# ============================
# 10) ZIP
# ============================
with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(OUT_DIR):
        for fn in files:
            full = os.path.join(root, fn)
            arc = os.path.relpath(full, start=".")
            zf.write(full, arc)

# ============================
# 11) Salida textual (filas y SHA-256)
# ============================
def print_hashes(file_list):
    paths = {name: os.path.join(OUT_DIR, name) for name in file_list}
    csv_hashes = {name: sha256_file(paths[name]) for name in file_list}
    for name in file_list:
        path = paths[name]
        with open(path, "rb") as f:
            n_rows = sum(1 for _ in f) - 1
        print(f"{path}, rows={n_rows}, sha256={csv_hashes[name]}")
    print(f"{ZIP_PATH}")

csv_list = [
    "customers.csv","policies.csv","claims.csv",
    "unsuccessful_claims.csv","payments.csv","fraud_identification.csv",
    "monthly_fraud_rates.csv","README.md","QUALITY_REPORT.md"
]
print_hashes(csv_list)

# Sanity: unsuccessful a lo sumo 1 por claim
if len(unsuccessful_claims) > 0:
    dup_uns = unsuccessful_claims.duplicated(subset=["claim_id"], keep=False).sum()
    print(f"Check multiplicidad unsuccessful (duplicados por claim_id): {int(dup_uns)}")
# </editor-fold>

```

    Content\customers.csv, rows=50000, sha256=1d647266a0f08c737bbbb2180d1915036a99c08e5bc8188a51f5456f581396e7
    Content\policies.csv, rows=60000, sha256=c986b3692c94b4fb960eaa509f8eb676d26a8a19bb9b6549f919effb1301b364
    Content\claims.csv, rows=80000, sha256=2eebc6ffa7d20f6def4042060495e7743db856c402f1e709425a1090245bda1c
    Content\unsuccessful_claims.csv, rows=15000, sha256=be74c94028d42a4dc8e11185fbf0db9c18cac881b215241c008025d7b1225dc7
    Content\payments.csv, rows=151673, sha256=09d73f6cf516f38857debe4dd1ba0ccc683eefee5361651edcbdc5c8d269a89a
    Content\fraud_identification.csv, rows=103347, sha256=9b2b7d6870935793c6de1f4a7f5a44708c77af1d66c6486814f39cecc4811b36
    Content\monthly_fraud_rates.csv, rows=20, sha256=f1896ab289bb6c8455063fe1ca0f87da3262e088d9221f811eb4e3040647c25c
    Content\README.md, rows=29, sha256=8a54a8a2635e81d632f5cbc29a4b91560859c2fd2822e8f628d1efcdd7d23dcb
    Content\QUALITY_REPORT.md, rows=65, sha256=2fae19b7a99425efec7c9be7053a042ba199bfe21561a66fa9e640e6d49c64ea
    auto_ins_dw_synth.zip
    Check multiplicidad unsuccessful (duplicados por claim_id): 0
    


```python

```

---
## Reglas generales (obligatorias)

1. **Semilla fija:** 2025 para toda aleatoriedad (Python/NumPy/modelos).  
2. **Reproducibilidad:** al finalizar, imprimí hash (sha256) y conteos de la **ABT final**.  
3. **Anti‑leakage:**  
   - Prohibido usar `close_date` del *mismo reclamo* como feature.  
   - Tablas **post‑t0** del mismo reclamo (`unsuccessful_claims`, `payments`, `fraud_identification`) **no son features** del reclamo actual.  
   - t0 = report_date del claim. Cualquier agregado por cliente/póliza debe filtrar **estrictamente** por fechas `< t0`. Cualquier cosa posterior (p. ej., decision_date, check_date, payment_date) no puede entrar como feature; sí puede usarse para definir el target si el diseño lo requiere.

4. **Unidad de análisis:** **una fila = un `claim_id`** en la ABT.  
5. **Splits temporales sugeridos (con ventana fija de 90 días)**:

Nota: Asegurar que todos tengan 90 días completos de observación antes de la ultima fecha.



# Paso 1 — Entender y explorar las bases (EDA)


**Objetivo:** validar calidad mínima y comprender el contexto del negocio.

**Qué se espera:**  
- Verificá **unicidad de PKs**
- Chequeá **reglas temporales**: que las fechas de accidente caigan dentro de la vigencia de la póliza, que la fecha de reporte sea posterior al accidente, que la fecha de cierre no viole el orden lógico, y que todo caiga dentro del período 2024–2025.

  - `effective_from < effective_to` en pólizas.  
  - `accident_date ∈ [effective_from, effective_to]`.  
  - `report_date ≥ accident_date`.  
  - `close_date ≥ report_date` o `NULL`.  
  - `decision_date/payment_date/check_date ≥ report_date`.  

- Identificar **valores faltantes y outliers plausibles** (ej.: montos reclamados o primas exageradamente grandes). Sugerir el mejor tratamiento

- Observar **distribuciones claves**: ¿cómo se reparte el monto reclamado por tipo de siniestro?, ¿qué diferencias aparecen entre coberturas o regiones?, ¿cuántos reclamos suele tener un cliente en promedio? Frecuencia de reclamos por customer_id (percentiles).

**Entrega de este paso:** un breve texto con **hallazgos** (bullets) y eventuales riesgos/sesgos detectados.


```python
import pandas as pd
import numpy as np
# <editor-fold>
# ==== CONFIG ====
PATH = 'Content/'  # Cambiá si tus CSV están en otro lugar
START, END = pd.Timestamp('2024-01-01'), pd.Timestamp('2025-12-31')

# ==== LOAD ====
policies = pd.read_csv(
    PATH+'policies.csv',
    parse_dates=['effective_from','effective_to']
)

claims = pd.read_csv(
    PATH+'claims.csv',
    parse_dates=['accident_date','report_date','close_date']
)

uns = pd.read_csv(
    PATH+'unsuccessful_claims.csv',
    parse_dates=['decision_date']
) if (pd.io.common.file_exists(PATH+'unsuccessful_claims.csv')) else pd.DataFrame()

pays = pd.read_csv(
    PATH+'payments.csv',
    parse_dates=['payment_date']
) if (pd.io.common.file_exists(PATH+'payments.csv')) else pd.DataFrame()

fraud = pd.read_csv(
    PATH+'fraud_identification.csv',
    parse_dates=['check_date']
) if (pd.io.common.file_exists(PATH+'fraud_identification.csv')) else pd.DataFrame()

# ==== HELPERS ====
def in_range(s, start=START, end=END):
    return s.isna() | ((s >= start) & (s <= end))

def show_viol(name, df, n=5):
    print(f'\n--- {name}: {len(df):,} violaciones ---')
    if len(df):
        print(df.head(n))

# ==== 1) policies: effective_from < effective_to ====
viol_policies_order = policies[~(policies['effective_from'] < policies['effective_to'])]
show_viol('POLICIES effective_from < effective_to', viol_policies_order)

# Rango temporal 2024–2025 (ambas fechas dentro del período)
viol_policies_range = policies[~(in_range(policies['effective_from']) & in_range(policies['effective_to']))]
show_viol('POLICIES fechas fuera de 2024–2025', viol_policies_range)

# ==== 2) claims reglas temporales y rango ====
# a) accident_date ∈ [effective_from, effective_to]
cl_pol = claims.merge(policies[['policy_id','effective_from','effective_to']], on='policy_id', how='left')
mask_acc_range = (cl_pol['accident_date'] >= cl_pol['effective_from']) & (cl_pol['accident_date'] <= cl_pol['effective_to'])
viol_claims_acc_in_policy = cl_pol[~mask_acc_range]
show_viol('CLAIMS accident_date fuera de vigencia de póliza', viol_claims_acc_in_policy[['claim_id','policy_id','accident_date','effective_from','effective_to']])

# b) report_date ≥ accident_date
viol_claims_report_after_acc = claims[~(claims['report_date'] >= claims['accident_date'])]
show_viol('CLAIMS report_date < accident_date', viol_claims_report_after_acc[['claim_id','accident_date','report_date']])

# c) close_date ≥ report_date o NULL
mask_close_ok = claims['close_date'].isna() | (claims['close_date'] >= claims['report_date'])
viol_claims_close_order = claims[~mask_close_ok]
show_viol('CLAIMS close_date < report_date (y no es NULL)', viol_claims_close_order[['claim_id','report_date','close_date']])

# d) rango 2024–2025 para accident/report/close
cols_c = ['accident_date','report_date','close_date']
viol_claims_range = claims.copy()
for c in cols_c:
    viol_claims_range = viol_claims_range[~in_range(viol_claims_range[c])]
show_viol('CLAIMS fechas fuera de 2024–2025 (en cualquiera de accident/report/close)', viol_claims_range[['claim_id']+cols_c])

# ==== 3) decision/payment/check_date ≥ report_date ====
# unsuccessful_claims
if len(uns):
    cl_uns = uns.merge(claims[['claim_id','report_date']], on='claim_id', how='left')
    viol_uns_rule = cl_uns[~(cl_uns['decision_date'] >= cl_uns['report_date'])]
    show_viol('UNSUCCESSFUL decision_date < report_date', viol_uns_rule[['claim_id','report_date','decision_date']])

    viol_uns_range = cl_uns[~in_range(cl_uns['decision_date'])]
    show_viol('UNSUCCESSFUL decision_date fuera de 2024–2025', viol_uns_range[['claim_id','decision_date']])

# payments
if len(pays):
    cl_pay = pays.merge(claims[['claim_id','report_date']], on='claim_id', how='left')
    viol_pay_rule = cl_pay[~(cl_pay['payment_date'] >= cl_pay['report_date'])]
    show_viol('PAYMENTS payment_date < report_date', viol_pay_rule[['claim_id','report_date','payment_date','payment_type','recovery_reason']])

    viol_pay_range = cl_pay[~in_range(cl_pay['payment_date'])]
    show_viol('PAYMENTS payment_date fuera de 2024–2025', viol_pay_range[['claim_id','payment_date']])

# fraud_identification
if len(fraud):
    cl_fraud = fraud.merge(claims[['claim_id','report_date']], on='claim_id', how='left')
    viol_fraud_rule = cl_fraud[~(cl_fraud['check_date'] >= cl_fraud['report_date'])]
    show_viol('FRAUD check_date < report_date', viol_fraud_rule[['claim_id','report_date','check_date','status']])

    viol_fraud_range = cl_fraud[~in_range(cl_fraud['check_date'])]
    show_viol('FRAUD check_date fuera de 2024–2025', viol_fraud_range[['claim_id','check_date']])

# ==== RESUMEN RÁPIDO ====
print('\n===== RESUMEN =====')
print('policies: order:', len(viol_policies_order), '| range:', len(viol_policies_range))
print('claims: acc_in_policy:', len(viol_claims_acc_in_policy), '| report_vs_acc:', len(viol_claims_report_after_acc),
      '| close_vs_report:', len(viol_claims_close_order), '| any_out_of_range:', len(viol_claims_range))
if len(uns):
    print('unsuccessful: rule:', len(viol_uns_rule), '| range:', len(viol_uns_range))
if len(pays):
    print('payments: rule:', len(viol_pay_rule), '| range:', len(viol_pay_range))
if len(fraud):
    print('fraud_identification: rule:', len(viol_fraud_rule), '| range:', len(viol_fraud_range))
# </editor-fold>
```

    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\3902957084.py:24: DtypeWarning: Columns (5) have mixed types. Specify dtype option on import or set low_memory=False.
      pays = pd.read_csv(
    

    
    --- POLICIES effective_from < effective_to: 0 violaciones ---
    
    --- POLICIES fechas fuera de 2024–2025: 0 violaciones ---
    
    --- CLAIMS accident_date fuera de vigencia de póliza: 0 violaciones ---
    
    --- CLAIMS report_date < accident_date: 0 violaciones ---
    
    --- CLAIMS close_date < report_date (y no es NULL): 0 violaciones ---
    
    --- CLAIMS fechas fuera de 2024–2025 (en cualquiera de accident/report/close): 0 violaciones ---
    
    --- UNSUCCESSFUL decision_date < report_date: 0 violaciones ---
    
    --- UNSUCCESSFUL decision_date fuera de 2024–2025: 0 violaciones ---
    
    --- PAYMENTS payment_date < report_date: 0 violaciones ---
    
    --- PAYMENTS payment_date fuera de 2024–2025: 0 violaciones ---
    
    --- FRAUD check_date < report_date: 0 violaciones ---
    
    --- FRAUD check_date fuera de 2024–2025: 0 violaciones ---
    
    ===== RESUMEN =====
    policies: order: 0 | range: 0
    claims: acc_in_policy: 0 | report_vs_acc: 0 | close_vs_report: 0 | any_out_of_range: 0
    unsuccessful: rule: 0 | range: 0
    payments: rule: 0 | range: 0
    fraud_identification: rule: 0 | range: 0
    


```python
# =====================================================
# 📊 ANÁLISIS DE RECLAMOS Y CLIENTES — VISUALIZACIÓN
# =====================================================
# <editor-fold>

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# === Cargar datasets (según diccionario DW) ===
PATH = "Content/"
customers = pd.read_csv(PATH + "customers.csv", parse_dates=["birth_date", "true_birth_date", "first_policy_date"])
claims = pd.read_csv(PATH + "claims.csv", parse_dates=["accident_date", "report_date", "close_date"])

# === 1️⃣ Reclamos por cliente ===
claims_per_customer = claims.groupby("customer_id")["claim_id"].count().reset_index(name="claim_count")

plt.figure(figsize=(8,6))
sns.boxplot(x=claims_per_customer["claim_count"], color="lightblue", showmeans=True,
            meanprops={"marker":"o", "markerfacecolor":"red", "markersize":8})
plt.title("Distribución de cantidad de reclamos por cliente")
plt.xlabel("Cantidad de reclamos por cliente")
plt.grid(axis="x", linestyle="--", alpha=0.7)
plt.show()

# Mostrar media y mediana en texto
mean_claims = claims_per_customer["claim_count"].mean()
median_claims = claims_per_customer["claim_count"].median()
print(f"📈 Media de reclamos por cliente: {mean_claims:.2f}")
print(f"📊 Mediana de reclamos por cliente: {median_claims:.2f}")

# === 2️⃣ Frecuencia de reclamo (histograma) ===
plt.figure(figsize=(8,6))
sns.histplot(claims_per_customer["claim_count"], bins=30, kde=True, color="steelblue")
plt.title("Frecuencia de cantidad de reclamos por cliente")
plt.xlabel("Cantidad de reclamos")
plt.ylabel("Frecuencia")
plt.grid(alpha=0.3)
plt.show()

# === 3️⃣ Distribución de income_band (categoría) ===
plt.figure(figsize=(7,5))
sns.countplot(data=customers, x="income_band", order=["Low","Medium","High","VeryHigh"], palette="viridis")
plt.title("Distribución de clientes por income_band")
plt.xlabel("Income Band")
plt.ylabel("Cantidad de clientes")
plt.grid(axis="y", alpha=0.3)
plt.show()

# === 4️⃣ Countplot de clientes por provincia ===
plt.figure(figsize=(12,6))
sns.countplot(data=customers, y="province", order=customers["province"].value_counts().index, palette="coolwarm")
plt.title("Cantidad de clientes por provincia")
plt.xlabel("Cantidad de clientes")
plt.ylabel("Provincia")
plt.grid(axis="x", alpha=0.3)
plt.show()

# === 5️⃣ Countplot de clientes por género ===
plt.figure(figsize=(6,4))
sns.countplot(data=customers, x="gender", palette="pastel")
plt.title("Distribución de clientes por género")
plt.xlabel("Género")
plt.ylabel("Cantidad de clientes")
plt.grid(axis="y", alpha=0.3)
plt.show()

# === 6️⃣ Verificación de duplicados en national_id ===
duplicates_nid = customers[customers["national_id"].duplicated(keep=False)]

if duplicates_nid.empty:
    print("✅ No hay duplicados en national_id.")
else:
    print(f"⚠️ Hay {duplicates_nid['national_id'].nunique()} duplicados en national_id:")
    display(duplicates_nid.sort_values("national_id"))
# </editor-fold>

```


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_8_0.png)
    


    📈 Media de reclamos por cliente: 2.73
    📊 Mediana de reclamos por cliente: 2.00
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_8_2.png)
    


    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\1202675345.py:43: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(data=customers, x="income_band", order=["Low","Medium","High","VeryHigh"], palette="viridis")
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_8_4.png)
    


    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\1202675345.py:52: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(data=customers, y="province", order=customers["province"].value_counts().index, palette="coolwarm")
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_8_6.png)
    


    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\1202675345.py:61: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(data=customers, x="gender", palette="pastel")
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_8_8.png)
    


    ✅ No hay duplicados en national_id.
    


```python
# =====================================================
# 📊 ANÁLISIS DE PÓLIZAS
# =====================================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# <editor-fold>

# === Cargar dataset ===
PATH = "Content/"
policies = pd.read_csv(PATH + "policies.csv", parse_dates=["effective_from","effective_to"])

# === 1️⃣ Countplot de vehicle_brand ===
plt.figure(figsize=(10,6))
sns.countplot(data=policies, y="vehicle_brand", order=policies["vehicle_brand"].value_counts().index, palette="viridis")
plt.title("Cantidad de pólizas por marca de vehículo")
plt.xlabel("Cantidad de pólizas")
plt.ylabel("Marca de vehículo")
plt.grid(axis="x", alpha=0.3)
plt.show()

# === 2️⃣ Countplot de vehicle_year ===
plt.figure(figsize=(10,6))
sns.countplot(data=policies, x="vehicle_year", color="steelblue")
plt.title("Distribución de año del vehículo")
plt.xlabel("Año del vehículo")
plt.ylabel("Cantidad de pólizas")
plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)
plt.show()

# === 3️⃣ Countplot de coverage_type ===
plt.figure(figsize=(7,5))
sns.countplot(data=policies, x="coverage_type", palette="Set2",
              order=["Terceros","TercerosPlus","TodoRiesgo"])
plt.title("Distribución de pólizas por tipo de cobertura")
plt.xlabel("Tipo de cobertura")
plt.ylabel("Cantidad de pólizas")
plt.grid(axis="y", alpha=0.3)
plt.show()

# === 4️⃣ Countplot de channel ===
plt.figure(figsize=(6,4))
sns.countplot(data=policies, x="channel", palette="pastel",
              order=policies["channel"].value_counts().index)
plt.title("Distribución de pólizas por canal de venta")
plt.xlabel("Canal de venta")
plt.ylabel("Cantidad de pólizas")
plt.grid(axis="y", alpha=0.3)
plt.show()

# === 5️⃣ Gráfico de dispersión de premium_annual ===
plt.figure(figsize=(8,5))
sns.scatterplot(data=policies, x="vehicle_year", y="premium_annual",
                hue="coverage_type", alpha=0.6, palette="tab10")
plt.title("Dispersión de la prima anual por año de vehículo")
plt.xlabel("Año del vehículo")
plt.ylabel("Prima anual (ARS)")
plt.legend(title="Tipo de cobertura", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.grid(alpha=0.3)
plt.show()
# </editor-fold>

```

    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\1195734998.py:15: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(data=policies, y="vehicle_brand", order=policies["vehicle_brand"].value_counts().index, palette="viridis")
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_9_1.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_9_2.png)
    


    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\1195734998.py:34: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(data=policies, x="coverage_type", palette="Set2",
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_9_4.png)
    


    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\1195734998.py:44: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.
    
      sns.countplot(data=policies, x="channel", palette="pastel",
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_9_6.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_9_7.png)
    



```python
# ============================================
# Visualización de claims.csv (EDA visual)
# Lord Tomas edition
# ============================================

# <editor-fold>

import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

# Asegurate de tener el DataFrame cargado
df = claims.copy()

# ---------- CONFIGURAR nombres de columnas ----------
COL_TYPE     = "claim_type"
COL_INJURY   = "injury_type"
COL_REGION   = "accident_region"
COL_AMOUNT   = "claimed_amount"
COL_FRAUD    = "fraud_flag"   # cambialo si tu dataset usa otro nombre (ej. "is_fraud", "fraudulent", etc.)

# ---------- 1) Countplot claim_type ----------
plt.figure(figsize=(8,4))
sns.countplot(data=df, x=COL_TYPE, order=df[COL_TYPE].value_counts().index)
plt.title("Frecuencia de reclamos por claim_type")
plt.xticks(rotation=30, ha="right")
plt.xlabel("Tipo de reclamo")
plt.ylabel("Cantidad de reclamos")
plt.tight_layout()
plt.show()

# ---------- 2) Countplot injury_type ----------
plt.figure(figsize=(8,4))
sns.countplot(data=df, x=COL_INJURY, order=df[COL_INJURY].value_counts().index)
plt.title("Frecuencia de reclamos por injury_type")
plt.xticks(rotation=30, ha="right")
plt.xlabel("Tipo de lesión")
plt.ylabel("Cantidad de reclamos")
plt.tight_layout()
plt.show()

# ---------- 3) Countplot accident_region ----------
plt.figure(figsize=(8,4))
sns.countplot(data=df, x=COL_REGION, order=df[COL_REGION].value_counts().index)
plt.title("Frecuencia de reclamos por accident_region")
plt.xticks(rotation=30, ha="right")
plt.xlabel("Región del accidente")
plt.ylabel("Cantidad de reclamos")
plt.tight_layout()
plt.show()

# ---------- 4) claimed_amount agrupado por claim_type × injury_type × accident_region ----------
agg = (df
       .groupby([COL_TYPE, COL_INJURY, COL_REGION], dropna=False)[COL_AMOUNT]
       .sum()
       .reset_index()
       .sort_values(COL_AMOUNT, ascending=False)
)

plt.figure(figsize=(10,6))
sns.barplot(data=agg, x=COL_TYPE, y=COL_AMOUNT, hue=COL_REGION, ci=None)
plt.title("Monto total reclamado por claim_type × accident_region")
plt.xticks(rotation=30, ha="right")
plt.ylabel("Monto total (claimed_amount)")
plt.tight_layout()
plt.show()

# ---------- 5) Monto total agrupado por fraude vs no fraude ----------
if COL_FRAUD in df.columns:
    fraud_agg = (df.groupby(COL_FRAUD)[COL_AMOUNT].sum().reset_index())
    plt.figure(figsize=(6,4))
    sns.barplot(data=fraud_agg, x=COL_FRAUD, y=COL_AMOUNT, palette="Set2")
    plt.title("Claim_amount total agrupado por fraude / no fraude")
    plt.xlabel("Fraude (1 = sí, 0 = no)")
    plt.ylabel("Monto total de claims")
    plt.tight_layout()
    plt.show()
else:
    print(f"⚠️ No encontré la columna {COL_FRAUD}. Cambiá COL_FRAUD al nombre real de tu variable de fraude.")
# </editor-fold>

```


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_10_0.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_10_1.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_10_2.png)
    


    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\3809245522.py:62: FutureWarning: 
    
    The `ci` parameter is deprecated. Use `errorbar=None` for the same effect.
    
      sns.barplot(data=agg, x=COL_TYPE, y=COL_AMOUNT, hue=COL_REGION, ci=None)
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_10_4.png)
    


    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\3809245522.py:73: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.
    
      sns.barplot(data=fraud_agg, x=COL_FRAUD, y=COL_AMOUNT, palette="Set2")
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_10_6.png)
    



```python
# ============================================
# Monto total claimeado: fraude vs no fraude
# ============================================

# <editor-fold>
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


sns.set(style="whitegrid")

df = claims.copy()

# --- Ajustar nombres si hace falta ---
COL_AMOUNT = "claimed_amount"
COL_FRAUD  = "fraud_flag"   # Cambialo si tu columna tiene otro nombre

# --- Agregamos el monto total por flag de fraude ---
agg_fraud = (df
             .groupby(COL_FRAUD, dropna=False)[COL_AMOUNT]
             .sum()
             .reset_index()
             .sort_values(COL_AMOUNT, ascending=False)
)

# --- Formateamos los valores a millones para mejor lectura ---
agg_fraud["claimed_amount_millions"] = agg_fraud[COL_AMOUNT] / 1_000_000

# --- Creamos el gráfico ---
plt.figure(figsize=(7,5))
ax = sns.barplot(
    data=agg_fraud,
    x=COL_FRAUD,
    y="claimed_amount_millions",
    palette=["#77dd77", "#ff6961"],   # verde = no fraude, rojo = fraude
    edgecolor="black"
)

# --- Etiquetas y título ---
plt.title("Monto total claimeado — Fraude vs No fraude", fontsize=14, weight="bold")
plt.xlabel("Fraude (1 = sí, 0 = no)")
plt.ylabel("Monto total claimeado (en millones)")
plt.xticks([0,1], ["No fraude", "Fraude"])
plt.tight_layout()

# --- Mostrar valores sobre las barras ---
for i, val in enumerate(agg_fraud["claimed_amount_millions"]):
    ax.text(i, val, f"{val:,.1f} M", ha='center', va='bottom', fontsize=11, weight="bold")

plt.show()

# --- Mostrar resumen numérico ---
display(agg_fraud[[COL_FRAUD, "claimed_amount_millions"]])

# </editor-fold>
```

    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\1101636500.py:32: FutureWarning: 
    
    Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.
    
      ax = sns.barplot(
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_11_1.png)
    



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>fraud_flag</th>
      <th>claimed_amount_millions</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>8305.914908</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>1855.968309</td>
    </tr>
  </tbody>
</table>
</div>



```python
# =======================================================
# Conteo de fraudes y no fraudes por claim_type
# =======================================================
# <editor-fold>
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

df = claims.copy()

# ---- Ajustar nombres de columnas si hace falta ----
COL_TYPE  = "claim_type"
COL_FRAUD = "fraud_flag"   # Cambiar si tu columna tiene otro nombre

# ---- Agrupar por tipo de reclamo y flag de fraude ----
fraud_counts = (
    df.groupby([COL_TYPE, COL_FRAUD])[COL_TYPE]
      .count()
      .reset_index(name="count")
)

# ---- Ordenar claim_types por total de casos ----
order = (
    df.groupby(COL_TYPE)[COL_TYPE]
      .count()
      .sort_values(ascending=False)
      .index
)

# ---- Gráfico de barras agrupadas ----
plt.figure(figsize=(10,6))
sns.barplot(
    data=fraud_counts,
    x=COL_TYPE,
    y="count",
    hue=COL_FRAUD,
    palette=["#77dd77", "#ff6961"],   # verde = no fraude, rojo = fraude
    order=order
)

plt.title("Cantidad de reclamos por tipo y flag de fraude", fontsize=14, weight="bold")
plt.xlabel("Tipo de reclamo")
plt.ylabel("Cantidad de reclamos")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Fraude", labels=["No fraude (0)", "Fraude (1)"])
plt.tight_layout()
plt.show()

# ---- Mostrar tabla resumen numérica ----
display(fraud_counts.pivot(index=COL_TYPE, columns=COL_FRAUD, values="count").fillna(0))

# </editor-fold>

```


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_12_0.png)
    



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>fraud_flag</th>
      <th>0</th>
      <th>1</th>
    </tr>
    <tr>
      <th>claim_type</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Collision</th>
      <td>33560</td>
      <td>2487</td>
    </tr>
    <tr>
      <th>Glass</th>
      <td>9354</td>
      <td>247</td>
    </tr>
    <tr>
      <th>Injury</th>
      <td>13934</td>
      <td>2175</td>
    </tr>
    <tr>
      <th>Other</th>
      <td>6040</td>
      <td>363</td>
    </tr>
    <tr>
      <th>Theft</th>
      <td>10417</td>
      <td>1423</td>
    </tr>
  </tbody>
</table>
</div>



```python
# =======================================================
# Conteo de fraudes y no fraudes por provincia
# =======================================================
# <editor-fold>
sns.set(style="whitegrid")

df = claims.copy()

# --- Ajustar nombres según tu dataset ---
COL_REGION = "accident_region"    # Cambialo si tu dataset usa 'accident_region' o 'region'
COL_FRAUD  = "fraud_flag"  # 1 = fraude, 0 = no fraude

# --- Verificar que existan ---
assert COL_REGION in df.columns, f"No existe la columna '{COL_REGION}' en claims"
assert COL_FRAUD in df.columns, f"No existe la columna '{COL_FRAUD}' en claims"

# --- Agrupar por provincia y fraude ---
prov_counts = (
    df.groupby([COL_REGION, COL_FRAUD])[COL_REGION]
      .count()
      .reset_index(name="count")
)

# --- Ordenar provincias por cantidad total de reclamos ---
order = (
    df.groupby(COL_REGION)[COL_REGION]
      .count()
      .sort_values(ascending=False)
      .index
)

# --- Gráfico de barras agrupadas ---
plt.figure(figsize=(12,6))
sns.barplot(
    data=prov_counts,
    x=COL_REGION,
    y="count",
    hue=COL_FRAUD,
    order=order,
    palette=["#77dd77", "#ff6961"],   # verde = no fraude, rojo = fraude
    edgecolor="black"
)

plt.title("Cantidad de reclamos por provincia y flag de fraude", fontsize=14, weight="bold")
plt.xlabel("Provincia")
plt.ylabel("Cantidad de reclamos")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Fraude", labels=["No fraude (0)", "Fraude (1)"])
plt.tight_layout()
plt.show()

# --- Mostrar tabla resumen numérica ---
pivot_prov = prov_counts.pivot(index=COL_REGION, columns=COL_FRAUD, values="count").fillna(0)
pivot_prov["Total"] = pivot_prov.sum(axis=1)
display(pivot_prov.sort_values("Total", ascending=False))
# </editor-fold>
```


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_13_0.png)
    



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>fraud_flag</th>
      <th>0</th>
      <th>1</th>
      <th>Total</th>
    </tr>
    <tr>
      <th>accident_region</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>NOA</th>
      <td>16727</td>
      <td>1548</td>
      <td>18275</td>
    </tr>
    <tr>
      <th>Patagonia</th>
      <td>14817</td>
      <td>1553</td>
      <td>16370</td>
    </tr>
    <tr>
      <th>Centro</th>
      <td>12431</td>
      <td>804</td>
      <td>13235</td>
    </tr>
    <tr>
      <th>NEA</th>
      <td>12031</td>
      <td>1067</td>
      <td>13098</td>
    </tr>
    <tr>
      <th>Cuyo</th>
      <td>9956</td>
      <td>723</td>
      <td>10679</td>
    </tr>
    <tr>
      <th>AMBA</th>
      <td>7343</td>
      <td>1000</td>
      <td>8343</td>
    </tr>
  </tbody>
</table>
</div>



```python
# =======================================================
# Conteo de fraudes y no fraudes por tipo de lesión
# =======================================================
#<editor-fold>

sns.set(style="whitegrid")

df = claims.copy()

# --- Ajustar nombres según tu dataset ---
COL_INJURY = "injury_type"   # Cambialo si tu dataset usa otro nombre
COL_FRAUD  = "fraud_flag"    # 1 = fraude, 0 = no fraude

# --- Verificar que existan ---
assert COL_INJURY in df.columns, f"No existe la columna '{COL_INJURY}' en claims"
assert COL_FRAUD in df.columns, f"No existe la columna '{COL_FRAUD}' en claims"

# --- Agrupar por tipo de lesión y fraude ---
injury_counts = (
    df.groupby([COL_INJURY, COL_FRAUD])[COL_INJURY]
      .count()
      .reset_index(name="count")
)

# --- Ordenar injury_type por cantidad total de reclamos ---
order = (
    df.groupby(COL_INJURY)[COL_INJURY]
      .count()
      .sort_values(ascending=False)
      .index
)

# --- Gráfico de barras agrupadas ---
plt.figure(figsize=(10,6))
sns.barplot(
    data=injury_counts,
    x=COL_INJURY,
    y="count",
    hue=COL_FRAUD,
    order=order,
    palette=["#77dd77", "#ff6961"],   # verde = no fraude, rojo = fraude
    edgecolor="black"
)

plt.title("Cantidad de reclamos por tipo de lesión y flag de fraude", fontsize=14, weight="bold")
plt.xlabel("Tipo de lesión")
plt.ylabel("Cantidad de reclamos")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Fraude", labels=["No fraude (0)", "Fraude (1)"])
plt.tight_layout()
plt.show()

# --- Tabla resumen (numérica) ---
pivot_injury = injury_counts.pivot(index=COL_INJURY, columns=COL_FRAUD, values="count").fillna(0)
pivot_injury["Total"] = pivot_injury.sum(axis=1)
display(pivot_injury.sort_values("Total", ascending=False))
# </editor-fold>
```


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_14_0.png)
    



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>fraud_flag</th>
      <th>0</th>
      <th>1</th>
      <th>Total</th>
    </tr>
    <tr>
      <th>injury_type</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>SoftTissue</th>
      <td>7474</td>
      <td>1354</td>
      <td>8828</td>
    </tr>
    <tr>
      <th>Other</th>
      <td>2885</td>
      <td>381</td>
      <td>3266</td>
    </tr>
    <tr>
      <th>Fracture</th>
      <td>2158</td>
      <td>260</td>
      <td>2418</td>
    </tr>
    <tr>
      <th>MissingInjury</th>
      <td>1417</td>
      <td>180</td>
      <td>1597</td>
    </tr>
  </tbody>
</table>
</div>



```python
# =======================================================
# Evolución temporal de fechas en claims.csv
# =======================================================
# <editor-fold>
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

df = claims.copy()

# --- Ajustar nombres si hace falta ---
COL_ACCIDENT = "accident_date"
COL_REPORT   = "report_date"
COL_CLOSE    = "close_date"

# --- Convertir a datetime ---
for col in [COL_ACCIDENT, COL_REPORT, COL_CLOSE]:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")

# --- Crear columnas de año y mes ---
for col in [COL_ACCIDENT, COL_REPORT, COL_CLOSE]:
    df[f"{col}_month"] = df[col].dt.to_period("M").dt.to_timestamp()
    df[f"{col}_year"]  = df[col].dt.year

# --- Agrupar por mes ---
acc_monthly   = df.groupby(f"{COL_ACCIDENT}_month")[COL_ACCIDENT].count().rename("Accidents")
report_monthly= df.groupby(f"{COL_REPORT}_month")[COL_REPORT].count().rename("Reports")
close_monthly = df.groupby(f"{COL_CLOSE}_month")[COL_CLOSE].count().rename("Closures")

# --- Unir todo en un solo DataFrame temporal ---
monthly_counts = pd.concat([acc_monthly, report_monthly, close_monthly], axis=1).fillna(0)

# --- Gráfico: evolución mensual ---
plt.figure(figsize=(10,5))
sns.lineplot(data=monthly_counts)
plt.title("Evolución mensual de accidentes, reportes y cierres", fontsize=14, weight="bold")
plt.xlabel("Mes")
plt.ylabel("Cantidad de reclamos")
plt.legend(title="Tipo de fecha", labels=["Accidentes", "Reportes", "Cierres"])
plt.tight_layout()
plt.show()

# --- Tabla resumen mensual ---
display(monthly_counts.tail(24))  # últimos 24 meses aprox.

# --- Agrupar por año ---
acc_yearly   = df.groupby(f"{COL_ACCIDENT}_year")[COL_ACCIDENT].count().rename("Accidents")
report_yearly= df.groupby(f"{COL_REPORT}_year")[COL_REPORT].count().rename("Reports")
close_yearly = df.groupby(f"{COL_CLOSE}_year")[COL_CLOSE].count().rename("Closures")

# --- Unir tabla anual ---
yearly_counts = pd.concat([acc_yearly, report_yearly, close_yearly], axis=1).fillna(0).astype(int)

print("\n📅 Cantidad de reclamos por año:")
display(yearly_counts)
# </editor-fold>
```


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_15_0.png)
    



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Accidents</th>
      <th>Reports</th>
      <th>Closures</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2024-01-01</th>
      <td>25</td>
      <td>13</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2024-02-01</th>
      <td>123</td>
      <td>54</td>
      <td>8</td>
    </tr>
    <tr>
      <th>2024-03-01</th>
      <td>239</td>
      <td>119</td>
      <td>36</td>
    </tr>
    <tr>
      <th>2024-04-01</th>
      <td>431</td>
      <td>224</td>
      <td>77</td>
    </tr>
    <tr>
      <th>2024-05-01</th>
      <td>777</td>
      <td>369</td>
      <td>182</td>
    </tr>
    <tr>
      <th>2024-06-01</th>
      <td>1018</td>
      <td>611</td>
      <td>257</td>
    </tr>
    <tr>
      <th>2024-07-01</th>
      <td>1407</td>
      <td>905</td>
      <td>468</td>
    </tr>
    <tr>
      <th>2024-08-01</th>
      <td>1827</td>
      <td>1097</td>
      <td>660</td>
    </tr>
    <tr>
      <th>2024-09-01</th>
      <td>2342</td>
      <td>2156</td>
      <td>938</td>
    </tr>
    <tr>
      <th>2024-10-01</th>
      <td>2763</td>
      <td>2337</td>
      <td>1446</td>
    </tr>
    <tr>
      <th>2024-11-01</th>
      <td>3364</td>
      <td>3291</td>
      <td>1980</td>
    </tr>
    <tr>
      <th>2024-12-01</th>
      <td>4133</td>
      <td>4264</td>
      <td>2498</td>
    </tr>
    <tr>
      <th>2025-01-01</th>
      <td>4584</td>
      <td>4059</td>
      <td>3163</td>
    </tr>
    <tr>
      <th>2025-02-01</th>
      <td>5040</td>
      <td>5229</td>
      <td>3237</td>
    </tr>
    <tr>
      <th>2025-03-01</th>
      <td>6443</td>
      <td>6851</td>
      <td>4161</td>
    </tr>
    <tr>
      <th>2025-04-01</th>
      <td>7212</td>
      <td>7236</td>
      <td>5210</td>
    </tr>
    <tr>
      <th>2025-05-01</th>
      <td>9111</td>
      <td>9799</td>
      <td>6126</td>
    </tr>
    <tr>
      <th>2025-06-01</th>
      <td>10436</td>
      <td>10462</td>
      <td>7545</td>
    </tr>
    <tr>
      <th>2025-07-01</th>
      <td>13262</td>
      <td>10462</td>
      <td>12248</td>
    </tr>
    <tr>
      <th>2025-08-01</th>
      <td>5463</td>
      <td>10462</td>
      <td>14919</td>
    </tr>
  </tbody>
</table>
</div>


    
    📅 Cantidad de reclamos por año:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Accidents</th>
      <th>Reports</th>
      <th>Closures</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2024</th>
      <td>18449</td>
      <td>15440</td>
      <td>8551</td>
    </tr>
    <tr>
      <th>2025</th>
      <td>61551</td>
      <td>64560</td>
      <td>56609</td>
    </tr>
  </tbody>
</table>
</div>



```python
import pandas as pd
import matplotlib.pyplot as plt

# Cargar el archivo claims.csv desde la carpeta /content/
claims = pd.read_csv('Content/claims.csv')

# Crear un gráfico de dispersión del claim_amount
plt.figure(figsize=(10, 6))
plt.scatter(claims.index, claims['claimed_amount'], alpha=0.5)
plt.title('Dispersión del Claim Amount para Detectar Outliers')
plt.xlabel('Índice del Reclamo')
plt.ylabel('Claim Amount')
plt.show()

```


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_16_0.png)
    



```python
import pandas as pd
import matplotlib.pyplot as plt

# Cargar el archivo claims.csv desde la carpeta /content/
claims = pd.read_csv('Content/claims.csv')

# Asegurarnos de que la fecha esté en formato datetime
claims['accident_date'] = pd.to_datetime(claims['accident_date'])

# Crear un gráfico de dispersión con accident_date en el eje X y claim_amount en el eje Y
plt.figure(figsize=(10, 6))
plt.scatter(claims['accident_date'], claims['claimed_amount'], alpha=0.5)
plt.title('Dispersión de Claim Amount por Fecha del Reclamo')
plt.xlabel('Fecha del Reclamo')
plt.ylabel('Claim Amount')
plt.xticks(rotation=45)
plt.show()

```


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_17_0.png)
    



```python
import pandas as pd
import matplotlib.pyplot as plt

# Cargar el archivo payments.csv desde la carpeta /content/
payments = pd.read_csv('Content/payments.csv')

# Asegurarnos de que la fecha de pago esté en formato datetime
payments['payment_date'] = pd.to_datetime(payments['payment_date'])

# Crear un gráfico de dispersión con payment_date en el eje X y payment_amount en el eje Y
plt.figure(figsize=(10, 6))
plt.scatter(payments['payment_date'], payments['payment_amount'], alpha=0.5)
plt.title('Dispersión de Payment Amount por Fecha de Pago')
plt.xlabel('Fecha de Pago')
plt.ylabel('Payment Amount')
plt.xticks(rotation=45)
plt.show()
```

    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\3897690011.py:5: DtypeWarning: Columns (5) have mixed types. Specify dtype option on import or set low_memory=False.
      payments = pd.read_csv('Content/payments.csv')
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_18_1.png)
    



```python
# =====================================================
# 🕵️‍♂️ CLIENTES CON +4 RECLAMOS Y FRAUDES
# =====================================================
import pandas as pd

# === Cargar claims ===
PATH = "Content/"
claims = pd.read_csv(PATH + "claims.csv", parse_dates=["accident_date", "report_date", "close_date"])

# === 1️⃣ Contar cantidad de reclamos por cliente ===
claims_per_customer = claims.groupby("customer_id")["claim_id"].count().reset_index(name="claim_count")

# === 2️⃣ Filtrar los que tienen más de 4 reclamos ===
high_claimers = claims_per_customer[claims_per_customer["claim_count"] > 4]

# === 3️⃣ Cruzar con claims para ver sus fraudes ===
claims_high = claims.merge(high_claimers, on="customer_id", how="inner")

# === 4️⃣ Contar cuántos reclamos fraudulentos tuvieron ===
fraud_summary = (
    claims_high.groupby("customer_id")
    .agg(total_claims=("claim_id", "count"),
         fraud_claims=("fraud_flag", "sum"))
    .reset_index()
)

# === 5️⃣ Resultados ===
total_customers_over4 = fraud_summary["customer_id"].nunique()
total_fraud_claims = fraud_summary["fraud_claims"].sum()
print(f"👥 Clientes con más de 4 reclamos: {total_customers_over4}")
print(f"💥 Total de reclamos fraudulentos entre ellos: {int(total_fraud_claims)}")

# Mostrar los primeros casos
fraud_summary_sorted = fraud_summary.sort_values("fraud_claims", ascending=False)
display(fraud_summary_sorted.head(10))

```

    👥 Clientes con más de 4 reclamos: 4375
    💥 Total de reclamos fraudulentos entre ellos: 2424
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>customer_id</th>
      <th>total_claims</th>
      <th>fraud_claims</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1444</th>
      <td>C0016503</td>
      <td>13</td>
      <td>6</td>
    </tr>
    <tr>
      <th>3066</th>
      <td>C0034741</td>
      <td>10</td>
      <td>6</td>
    </tr>
    <tr>
      <th>1797</th>
      <td>C0020536</td>
      <td>9</td>
      <td>5</td>
    </tr>
    <tr>
      <th>1788</th>
      <td>C0020435</td>
      <td>8</td>
      <td>5</td>
    </tr>
    <tr>
      <th>3617</th>
      <td>C0041021</td>
      <td>9</td>
      <td>4</td>
    </tr>
    <tr>
      <th>1233</th>
      <td>C0013926</td>
      <td>7</td>
      <td>4</td>
    </tr>
    <tr>
      <th>2576</th>
      <td>C0029246</td>
      <td>8</td>
      <td>4</td>
    </tr>
    <tr>
      <th>1881</th>
      <td>C0021477</td>
      <td>9</td>
      <td>4</td>
    </tr>
    <tr>
      <th>4117</th>
      <td>C0047151</td>
      <td>6</td>
      <td>4</td>
    </tr>
    <tr>
      <th>2152</th>
      <td>C0024613</td>
      <td>6</td>
      <td>4</td>
    </tr>
  </tbody>
</table>
</div>



```python
# =======================================================
# Heatmap año × mes de cantidad de reclamos
# =======================================================
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sns.set(style="whitegrid")

df = claims.copy()

# --- Asegurar formato datetime ---
for col in ["accident_date", "report_date", "close_date"]:
    df[col] = pd.to_datetime(df[col], errors="coerce")

# --- Extraer año y mes ---
for col in ["accident_date", "report_date", "close_date"]:
    df[f"{col}_year"] = df[col].dt.year
    df[f"{col}_month"] = df[col].dt.month

# --- Función para crear pivot y graficar ---
def heatmap_for_date(col_name, title):
    pivot = (
        df.groupby([f"{col_name}_year", f"{col_name}_month"])[col_name]
          .count()
          .reset_index(name="count")
          .pivot(index=f"{col_name}_year", columns=f"{col_name}_month", values="count")
          .fillna(0)
          .astype(int)
    )

    plt.figure(figsize=(10,4))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="YlOrRd", cbar_kws={'label': 'Cantidad de reclamos'})
    plt.title(title, fontsize=14, weight="bold")
    plt.xlabel("Mes")
    plt.ylabel("Año")
    plt.xticks(ticks=range(0,12), labels=["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"], rotation=0)
    plt.tight_layout()
    plt.show()
    return pivot

# --- 1) Heatmap accidentes ---
heat_accident = heatmap_for_date("accident_date", "Heatmap de Accidentes por Año y Mes")

# --- 2) Heatmap reportes ---
heat_report = heatmap_for_date("report_date", "Heatmap de Reportes por Año y Mes")

# --- 3) Heatmap cierres ---
heat_close = heatmap_for_date("close_date", "Heatmap de Cierres por Año y Mes")

# --- Mostrar las tablas base (opcional) ---
print("\nTablas base (conteos por año×mes):")
print("\nAccidentes:")
display(heat_accident)
print("\nReportes:")
display(heat_report)
print("\nCierres:")
display(heat_close)

```


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_20_0.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_20_1.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_20_2.png)
    


    
    Tablas base (conteos por año×mes):
    
    Accidentes:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>accident_date_month</th>
      <th>1</th>
      <th>2</th>
      <th>3</th>
      <th>4</th>
      <th>5</th>
      <th>6</th>
      <th>7</th>
      <th>8</th>
      <th>9</th>
      <th>10</th>
      <th>11</th>
      <th>12</th>
    </tr>
    <tr>
      <th>accident_date_year</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2024</th>
      <td>25</td>
      <td>123</td>
      <td>239</td>
      <td>431</td>
      <td>777</td>
      <td>1018</td>
      <td>1407</td>
      <td>1827</td>
      <td>2342</td>
      <td>2763</td>
      <td>3364</td>
      <td>4133</td>
    </tr>
    <tr>
      <th>2025</th>
      <td>4584</td>
      <td>5040</td>
      <td>6443</td>
      <td>7212</td>
      <td>9111</td>
      <td>10436</td>
      <td>13262</td>
      <td>5463</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>


    
    Reportes:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>report_date_month</th>
      <th>1</th>
      <th>2</th>
      <th>3</th>
      <th>4</th>
      <th>5</th>
      <th>6</th>
      <th>7</th>
      <th>8</th>
      <th>9</th>
      <th>10</th>
      <th>11</th>
      <th>12</th>
    </tr>
    <tr>
      <th>report_date_year</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2024</th>
      <td>13</td>
      <td>54</td>
      <td>119</td>
      <td>224</td>
      <td>369</td>
      <td>611</td>
      <td>905</td>
      <td>1097</td>
      <td>2156</td>
      <td>2337</td>
      <td>3291</td>
      <td>4264</td>
    </tr>
    <tr>
      <th>2025</th>
      <td>4059</td>
      <td>5229</td>
      <td>6851</td>
      <td>7236</td>
      <td>9799</td>
      <td>10462</td>
      <td>10462</td>
      <td>10462</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>


    
    Cierres:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>close_date_month</th>
      <th>1.0</th>
      <th>2.0</th>
      <th>3.0</th>
      <th>4.0</th>
      <th>5.0</th>
      <th>6.0</th>
      <th>7.0</th>
      <th>8.0</th>
      <th>9.0</th>
      <th>10.0</th>
      <th>11.0</th>
      <th>12.0</th>
    </tr>
    <tr>
      <th>close_date_year</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2024.0</th>
      <td>1</td>
      <td>8</td>
      <td>36</td>
      <td>77</td>
      <td>182</td>
      <td>257</td>
      <td>468</td>
      <td>660</td>
      <td>938</td>
      <td>1446</td>
      <td>1980</td>
      <td>2498</td>
    </tr>
    <tr>
      <th>2025.0</th>
      <td>3163</td>
      <td>3237</td>
      <td>4161</td>
      <td>5210</td>
      <td>6126</td>
      <td>7545</td>
      <td>12248</td>
      <td>14919</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>



```python
import pandas as pd
import matplotlib.pyplot as plt

# Cargar el dataset
payments = pd.read_csv('Content/payments.csv', parse_dates=['payment_date'])

# Asegurarnos de que payment_date sea realmente una fecha
payments['payment_date'] = pd.to_datetime(payments['payment_date'])

# Agrupar por año y mes, y sumar los montos pagados
payments['year_month'] = payments['payment_date'].dt.to_period('M')

# Total pagado por mes
monthly_totals = payments.groupby('year_month')['payment_amount'].sum()

# Filtrar por fraude (recovery_reason == 'Fraud')
fraud_payments = payments[payments['recovery_reason'] == 'Fraud']

# Total pagado por mes solo en casos de fraude
monthly_fraud_totals = fraud_payments.groupby('year_month')['payment_amount'].sum()

# Graficar total pagado por mes
plt.figure(figsize=(10, 5))
monthly_totals.plot(kind='bar', color='skyblue')
plt.title('Total pagado por mes')
plt.xlabel('Mes')
plt.ylabel('Monto total pagado')
plt.xticks(rotation=45)
plt.show()

# Graficar total pagado por mes en casos de fraude
plt.figure(figsize=(10, 5))
monthly_fraud_totals.plot(kind='bar', color='salmon')
plt.title('Total pagado por mes en casos de fraude')
plt.xlabel('Mes')
plt.ylabel('Monto total pagado (Fraude)')
plt.xticks(rotation=45)
plt.show()

```

    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\397232240.py:5: DtypeWarning: Columns (5) have mixed types. Specify dtype option on import or set low_memory=False.
      payments = pd.read_csv('Content/payments.csv', parse_dates=['payment_date'])
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_21_1.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_21_2.png)
    



```python
import pandas as pd
monthly_fraud = pd.read_csv("Content/monthly_fraud_rates.csv")
# Calcular sumas totales
total_fraud = monthly_fraud["n_fraud"].sum()
total_closed = monthly_fraud["n_closed"].sum()

# Crear gráfico comparativo
totals = [total_closed, total_fraud]
labels = ["Total Closed", "Total Fraud"]

plt.bar(labels, totals, color=["green", "red"])
plt.title("Comparación total de Closed vs Fraud")
plt.ylabel("Cantidad total de casos")
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Mostrar los valores arriba de cada barra
for i, v in enumerate(totals):
    plt.text(i, v + (v*0.01), str(v), ha='center', fontweight='bold')

plt.show()


```


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_22_0.png)
    


# Paso 2 — Definir el target y analizar % de fraude mensual

**Objetivo:**
 Construir un **label binario** a nivel reclamo (`fraud_flag`), **no** utilizable como feature, que capture fraude **posterior a t0**. Analizar su comportamiento mensual para diseñar correctamente los períodos de entrenamiento y validación OOS.

**Definición del target:**
Un reclamo será fraude (`1`) si en los 90 días posteriores a t0 = `report_date` [t0, t0 + 90 días] ocurre al menos uno de los siguientes eventos:

* Rechazo en `unsuccessful_claims` con `reason = 'SuspectedFraud'`.
* Estado `ConfirmedFraud` en `fraud_identification`.
* Pago en `payments` con `payment_type = 'Recovery'` y `recovery_reason = 'Fraud'`.

En caso contrario, se etiqueta como negativo (`0`).
**Importante:** estas señales posteriores a t0 no deben usarse como features, solo para construir el target.

**Análisis requerido:**
Calcular el % de fraude mensual sobre reclamos cerrados, usando como referencia el report_date. Interpretar correctamente los últimos meses de la serie: si muestran menor tasa, no significa menos fraude real, sino que esos reclamos todavía no cumplieron los 90 días de exposición para poder ser detectados. A partir de este análisis, proponer y justificar la división temporal en train, validación y test OOS.



```python
claims = pd.read_csv("Content/claims.csv")
payments = pd.read_csv("Content/payments.csv")
unsuccessful_claims = pd.read_csv("Content/unsuccessful_claims.csv")
customers = pd.read_csv("Content/customers.csv")
policies = pd.read_csv("Content/policies.csv")
fraud_identification = pd.read_csv("Content/fraud_identification.csv")
monthly_fraud_rates = pd.read_csv("Content/monthly_fraud_rates.csv")
print(claims.columns)
print(payments.columns)
print(unsuccessful_claims.columns)
print(customers.columns)
print(fraud_identification.columns)
print(monthly_fraud_rates.columns)
```

    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\412884819.py:2: DtypeWarning: Columns (5) have mixed types. Specify dtype option on import or set low_memory=False.
      payments = pd.read_csv("Content/payments.csv")
    

    Index(['claim_id', 'policy_id', 'customer_id', 'accident_date', 'report_date',
           'close_date', 'claim_type', 'injury_type', 'accident_region',
           'claimed_amount', 'fraud_flag'],
          dtype='object')
    Index(['payment_id', 'claim_id', 'payment_date', 'payment_amount',
           'payment_type', 'recovery_reason'],
          dtype='object')
    Index(['unsuccessful_id', 'claim_id', 'decision_date', 'reason', 'notes'], dtype='object')
    Index(['customer_id', 'national_id', 'gender', 'birth_date', 'true_birth_date',
           'age_years', 'city', 'province', 'income_band', 'first_policy_date'],
          dtype='object')
    Index(['fraud_event_id', 'claim_id', 'check_date', 'status', 'source',
           'notes'],
          dtype='object')
    Index(['rep_month', 'n_closed', 'n_fraud', 'rate'], dtype='object')
    


```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Carga
# -----------------------------
claims = pd.read_csv("Content/claims.csv")
payments = pd.read_csv("Content/payments.csv")
unsuccessful_claims = pd.read_csv("Content/unsuccessful_claims.csv")
customers = pd.read_csv("Content/customers.csv")
policies = pd.read_csv("Content/policies.csv")
fraud_identification = pd.read_csv("Content/fraud_identification.csv")
monthly_fraud_rates = pd.read_csv("Content/monthly_fraud_rates.csv")

# -----------------------------
# Fechas a datetime
# -----------------------------
to_dt = pd.to_datetime
claims["report_date"]   = to_dt(claims["report_date"])
claims["close_date"]    = to_dt(claims["close_date"], errors="coerce")
claims["accident_date"] = to_dt(claims["accident_date"])

payments["payment_date"] = to_dt(payments["payment_date"])
unsuccessful_claims["decision_date"] = to_dt(unsuccessful_claims["decision_date"])
fraud_identification["check_date"] = to_dt(fraud_identification["check_date"])

# -----------------------------
# Target ABT: fraud_flag_abt (0-90d post t0)
# -----------------------------
win = pd.Timedelta(days=90)

# Base [claim_id, report_date]
target = claims[["claim_id","report_date"]].drop_duplicates().copy()
target["fraud_flag_abt"] = 0

# 1) unsuccessful_claims: reason == 'SuspectedFraud' & decision_date in [t0, t0+90]
u = target.merge(unsuccessful_claims, on="claim_id", how="left")
mask_u = (
    (u["reason"] == "SuspectedFraud")
    & (u["decision_date"] >= u["report_date"])
    & (u["decision_date"] <= u["report_date"] + win)
)
ids_u = set(u.loc[mask_u, "claim_id"])

# 2) fraud_identification: status == 'ConfirmedFraud' & check_date in [t0, t0+90]
f = target.merge(fraud_identification, on="claim_id", how="left")
mask_f = (
    (f["status"] == "ConfirmedFraud")
    & (f["check_date"] >= f["report_date"])
    & (f["check_date"] <= f["report_date"] + win)
)
ids_f = set(f.loc[mask_f, "claim_id"])

# 3) payments: payment_type == 'Recovery' & recovery_reason == 'Fraud' & payment_date in [t0, t0+90]
p = target.merge(payments, on="claim_id", how="left")
mask_p = (
    (p["payment_type"] == "Recovery")
    & (p["recovery_reason"] == "Fraud")
    & (p["payment_date"] >= p["report_date"])
    & (p["payment_date"] <= p["report_date"] + win)
)
ids_p = set(p.loc[mask_p, "claim_id"])

fraud_ids = ids_u | ids_f | ids_p
target.loc[target["claim_id"].isin(fraud_ids), "fraud_flag_abt"] = 1

print(f"Fraudes detectados (target_fraud_abt=1): {target['fraud_flag_abt'].sum()} de {len(target)}")

# Agregar al claims (NO tocamos tu 'fraud_flag' original)
claims_abt = claims.merge(target, on=["claim_id","report_date"], how="left", validate="one_to_one")

# -----------------------------
# % fraude mensual sobre reclamos CERRADOS (por report_date)
# -----------------------------
closed = claims_abt[claims_abt["close_date"].notna()].copy()
closed["rep_month"] = closed["report_date"].dt.to_period("M")

# Versión "raw" (incluye últimos meses, sesgo a la baja por exposición <90d)
raw = (
    closed.groupby("rep_month")["fraud_flag_abt"]
    .agg(n_fraud="sum", n_closed="count")
    .reset_index()
)
raw["rate"] = (raw["n_fraud"] / raw["n_closed"] * 100).round(2)

# Versión "estable" (censurando últimos 90 días de report_date)
max_report = claims_abt["report_date"].max()
cutoff = max_report - win
closed_stable = closed[closed["report_date"] <= cutoff].copy()
stable = (
    closed_stable.groupby(closed_stable["report_date"].dt.to_period("M"))["fraud_flag_abt"]
    .agg(n_fraud="sum", n_closed="count")
    .reset_index()
    .rename(columns={"report_date":"rep_month"})
)
stable["rate"] = (stable["n_fraud"] / stable["n_closed"] * 100).round(2)

print("\nÚltimos 6 meses (raw):")
print(raw.tail(6))
print("\nÚltimos 6 meses (stable, censurado 90d):")
print(stable.tail(6))

# -----------------------------
# Plots
# -----------------------------
plt.figure(figsize=(12,5))
plt.plot(raw["rep_month"].astype(str), raw["rate"], marker="o", label="Raw")
plt.plot(stable["rep_month"].astype(str), stable["rate"], marker="o", label="Stable (censurado 90d)")
plt.title("% de fraude mensual (reclamos cerrados por report_date)")
plt.xlabel("Mes de reporte")
plt.ylabel("% fraude")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# Sugerencia programática de cortes temporales
# (usa el último mes 'estable' como tope para evitar exposición incompleta)
# -----------------------------
last_stable_month = stable["rep_month"].max()  # p.ej. '2025-06'
first_month = claims_abt["report_date"].dt.to_period("M").min()

# Ejemplo de split 60/20/20 sobre meses estables
months = pd.period_range(first_month, last_stable_month, freq="M")
n = len(months)
train_end   = months[int(n*0.6)-1]
valid_end   = months[int(n*0.8)-1]

suggestion = {
    "train_from": str(months[0]),
    "train_to":   str(train_end),
    "valid_from": str(train_end + 1),
    "valid_to":   str(valid_end),
    "test_from":  str(valid_end + 1),
    "test_to":    str(last_stable_month)
}
print("\nSugerencia de split temporal (por meses estables):")
print(suggestion)

```

    C:\Users\tomas\AppData\Local\Temp\ipykernel_5464\4019880068.py:9: DtypeWarning: Columns (5) have mixed types. Specify dtype option on import or set low_memory=False.
      payments = pd.read_csv("Content/payments.csv")
    

    Fraudes detectados (target_fraud_abt=1): 3593 de 80000
    
    Últimos 6 meses (raw):
       rep_month  n_fraud  n_closed  rate
    14   2025-03      331      5857  5.65
    15   2025-04      333      6186  5.38
    16   2025-05      447      8317  5.37
    17   2025-06      544      8871  6.13
    18   2025-07      525      8859  5.93
    19   2025-08      345      6031  5.72
    
    Últimos 6 meses (stable, censurado 90d):
       rep_month  n_fraud  n_closed  rate
    12   2025-01      167      3462  4.82
    13   2025-02      179      4474  4.00
    14   2025-03      331      5857  5.65
    15   2025-04      333      6186  5.38
    16   2025-05      447      8317  5.37
    17   2025-06       14       147  9.52
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_25_2.png)
    


    
    Sugerencia de split temporal (por meses estables):
    {'train_from': '2024-01', 'train_to': '2024-10', 'valid_from': '2024-11', 'valid_to': '2025-02', 'test_from': '2025-03', 'test_to': '2025-06'}
    


```python
# --- Recalcular versión 'estable' censurando meses incompletos ---
max_report = claims_abt["report_date"].max()
cutoff = max_report - pd.Timedelta(days=90)

# Mes máximo que se puede incluir completamente
max_month_stable = (cutoff - pd.offsets.MonthEnd(1)).to_period("M")

# Filtrar reclamos con mes <= max_month_stable
closed_stable = closed[closed["report_date"].dt.to_period("M") <= max_month_stable].copy()

stable = (
    closed_stable.groupby(closed_stable["report_date"].dt.to_period("M"))["fraud_flag_abt"]
    .agg(n_fraud="sum", n_closed="count")
    .reset_index()
    .rename(columns={"report_date": "rep_month"})
)
stable["rate"] = (stable["n_fraud"] / stable["n_closed"] * 100).round(2)

print(f"📅 Último mes estable incluido: {max_month_stable}")
print(stable.tail(6))

# Plot actualizado
plt.figure(figsize=(12,5))
plt.plot(stable["rep_month"].astype(str), stable["rate"], marker="o", label="Stable (censurado 90d)")
plt.title("% de fraude mensual — estable (últimos meses removidos)")
plt.xlabel("Mes de reporte")
plt.ylabel("% fraude")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

```

    📅 Último mes estable incluido: 2025-05
       rep_month  n_fraud  n_closed  rate
    11   2024-12      225      3611  6.23
    12   2025-01      167      3462  4.82
    13   2025-02      179      4474  4.00
    14   2025-03      331      5857  5.65
    15   2025-04      333      6186  5.38
    16   2025-05      447      8317  5.37
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_26_1.png)
    


# Paso 3 — Ingeniería de variables: cómo convertir historia en señales predictivas

**Objetivo:**  consolidar en una sola tabla **ABT rica** todos los atributos as‑of t0 + el target sin usar información del futuro.
Quedate solo con los reclamos de las fechas que usarías para modelar.


**Requisitos:**

* Una fila por claim_id.
* Flag Target
* Columnas mínimas: claim_id, customer_id, policy_id, t0 (= report_date), target, y todas las features derivadas.
* Guardar en abt.csv o abt.parquet con tipos correctos.
* Reportar hash (sha256), cantidad de filas y columnas para reproducibilidad.

**Regla de oro:** ninguna columna posterior a t0 del mismo claim** (p.ej., `close_date`, pagos, rechazos, eventos de investigación) puede entrar como feature.

**Ejemplos esperados (no exhaustivos):**


### 3.1. Rasgos del **reclamo actual (disponibles en t0):**

* **Tipo de siniestro** (`claim_type`) y **tipo de lesión** declarado (`injury_type`) en la denuncia.
* **Región del accidente** (`accident_region`), banderas “SoftTissue” vs. otras.
* **Monto reclamado declarado** (`claimed_amount`) y razones:

  * `log_claimed_amount` y `claim_to_premium_ratio = claimed_amount / premium_annual`.
  * Bins por cuantiles del ratio.

### 3.2. Rasgos del **cliente asegurado:**
  - **Del cliente:** género, provincia/ciudad, income_band, antigüedad como días desde first_policy_date hasta t0.

### 3.3. Rasgos de la póliza asociada y del riesgo técnico

* **Prima anual** (`premium_annual`) y transformaciones: `log_premium`, bins por cuartiles, *premium\_per\_year* (prima ajustada por antigüedad del vehículo).
* **Cobertura** (`coverage_type`) y **canal** (`channel`): one-hot / target encoding (sin mirar la etiqueta futura).
* **Región** (`region`) y **provincia** del cliente: categóricas con riesgo histórico (ver 5.4).
* **Año del vehículo** y **edad del vehículo** a t0: `vehicle_age = max(0, year(t0)-vehicle_year)`.


### 3.4. Historial del cliente/póliza (ventanas pre-t0)

Para cada `claim_id`, calculado **antes de t0**:

* **Reclamos previos** (cliente): conteo en **30/90/180/365 días**, tiempo desde el último reclamo (days since last claim), y **tasa de reclamos**
(previos / días).
* Días desde `first_policy_date`.
* **Reclamos previos por tipo** (cliente): conteos previos de Injury, Theft, etc.
* **Montos previos**:

  *  Suma/Media/mediana/percentiles de `claimed_amount` en esas ventanas.
  * *High-claim flag* si en el histórico hubo un reclamo en el top 5% de montos.
* **Pagos previos** (solo si su `payment_date ≤ t0`): suma/mean de pagos **no Recovery** para no inducir fuga; `recovery` queda fuera (casi siempre posterior y altamente leakage).

- **Tratamiento de montos:** considerar `log1p`/winsorización para atenuar outliers.

- **Variable original propia:** proponé al menos **1 feature nueva**, justificá su lógica y utilidad.

### 3.5. Variables de riesgo “contextuales”

* **Densidad reciente de reclamos** en la región del accidente (conteo de claims en la misma región/mes **antes de t0**; normalizado).
* **Historia del cliente por región** (si suele declarar accidentes fuera de su región de póliza).
* **Temporada/mes**: *dummies* por mes, cuidando los últimos meses incompletos (junio–agosto 2025 con menor tasa observada). Estas dummies son válidas como efecto calendario, **sin mirar información futura del caso**.

### 3.6. Calidad de datos y robustez

* Imputaciones simples y transparentes:

  * Categóricas faltantes → categoría “Missing”.
  * Numéricas faltantes → mediana global (o mediana por cobertura).
* Winsorización de **outliers** (p. ej., al p99) en montos y ratios para estabilizar el entrenamiento.
* Estandarización opcional (z-score) para modelos lineales.


```python
import pandas as pd
claims = pd.read_csv("Content/claims.csv")
payments = pd.read_csv("Content/payments.csv")
unsuccessful_claims = pd.read_csv("Content/unsuccessful_claims.csv")
customers = pd.read_csv("Content/customers.csv")
policies = pd.read_csv("Content/policies.csv")
fraud_identification = pd.read_csv("Content/fraud_identification.csv")
monthly_fraud_rates = pd.read_csv("Content/monthly_fraud_rates.csv")
print(claims.columns)
print(payments.columns)
print(unsuccessful_claims.columns)
print(customers.columns)
print(fraud_identification.columns)
print(monthly_fraud_rates.columns)

```

    C:\Users\tomas\AppData\Local\Temp\ipykernel_51076\3783148395.py:3: DtypeWarning: Columns (5) have mixed types. Specify dtype option on import or set low_memory=False.
      payments = pd.read_csv("Content/payments.csv")
    

    Index(['claim_id', 'policy_id', 'customer_id', 'accident_date', 'report_date',
           'close_date', 'claim_type', 'injury_type', 'accident_region',
           'claimed_amount', 'fraud_flag'],
          dtype='object')
    Index(['payment_id', 'claim_id', 'payment_date', 'payment_amount',
           'payment_type', 'recovery_reason'],
          dtype='object')
    Index(['unsuccessful_id', 'claim_id', 'decision_date', 'reason', 'notes'], dtype='object')
    Index(['customer_id', 'national_id', 'gender', 'birth_date', 'true_birth_date',
           'age_years', 'city', 'province', 'income_band', 'first_policy_date'],
          dtype='object')
    Index(['fraud_event_id', 'claim_id', 'check_date', 'status', 'source',
           'notes'],
          dtype='object')
    Index(['rep_month', 'n_closed', 'n_fraud', 'rate'], dtype='object')
    


```python
# --- Paso 3: Creando ABT Base (Versión Corregida) ---
print("--- Paso 3: Creando ABT Base ---")

# 1. Conversión de Fechas (¡IMPORTANTE!)
print("Convirtiendo fechas a datetime...")
claims['report_date'] = pd.to_datetime(claims['report_date'])
claims['accident_date'] = pd.to_datetime(claims['accident_date'])
policies['effective_from'] = pd.to_datetime(policies['effective_from'])
policies['effective_to'] = pd.to_datetime(policies['effective_to'])
customers['first_policy_date'] = pd.to_datetime(customers['first_policy_date'])

# 2. Tabla principal: claims
abt = claims.copy()

# 3. Definir t0 y target
abt['t0'] = abt['report_date']
abt['target'] = abt['fraud_flag']

# 4. Joins (¡LA FORMA CORREGIDA!)

#    Preparamos 'policies' para el merge.
#    Eliminamos 'customer_id' de 'policies' para evitar el conflicto de nombres,
#    ya que 'abt' (desde 'claims') ya tiene el 'customer_id' que necesitamos.
policies_to_merge = policies.drop(columns=['customer_id'])

#    Merge 1: ABT (claims) + Policies (sin el customer_id duplicado)
abt = abt.merge(policies_to_merge, on='policy_id', how='left')

#    Merge 2: ABT (claims+policies) + Customers
#    Ahora esto SÍ funciona, porque 'customer_id' sigue existiendo en 'abt'.
abt = abt.merge(customers, on='customer_id', how='left')

print(f"Filas en ABT base: {len(abt)}")
print("\n--- Columnas de la ABT (revisa que 'customer_id' esté aquí) ---")
print(abt.info())
```

    --- Paso 3: Creando ABT Base ---
    Convirtiendo fechas a datetime...
    Filas en ABT base: 80000
    
    --- Columnas de la ABT (revisa que 'customer_id' esté aquí) ---
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 80000 entries, 0 to 79999
    Data columns (total 31 columns):
     #   Column             Non-Null Count  Dtype         
    ---  ------             --------------  -----         
     0   claim_id           80000 non-null  object        
     1   policy_id          80000 non-null  object        
     2   customer_id        80000 non-null  object        
     3   accident_date      80000 non-null  datetime64[ns]
     4   report_date        80000 non-null  datetime64[ns]
     5   close_date         65160 non-null  object        
     6   claim_type         80000 non-null  object        
     7   injury_type        16109 non-null  object        
     8   accident_region    80000 non-null  object        
     9   claimed_amount     80000 non-null  float64       
     10  fraud_flag         80000 non-null  int64         
     11  t0                 80000 non-null  datetime64[ns]
     12  target             80000 non-null  int64         
     13  vehicle_brand      80000 non-null  object        
     14  vehicle_model      80000 non-null  object        
     15  vehicle_year       80000 non-null  int64         
     16  effective_from     80000 non-null  datetime64[ns]
     17  effective_to       80000 non-null  datetime64[ns]
     18  coverage_type      80000 non-null  object        
     19  premium_annual     80000 non-null  float64       
     20  channel            80000 non-null  object        
     21  region             80000 non-null  object        
     22  national_id        80000 non-null  int64         
     23  gender             80000 non-null  object        
     24  birth_date         80000 non-null  object        
     25  true_birth_date    80000 non-null  object        
     26  age_years          80000 non-null  float64       
     27  city               78389 non-null  object        
     28  province           80000 non-null  object        
     29  income_band        76170 non-null  object        
     30  first_policy_date  80000 non-null  datetime64[ns]
    dtypes: datetime64[ns](6), float64(3), int64(4), object(18)
    memory usage: 18.9+ MB
    None
    


```python
# --- Eliminación de Columnas con Leakage ---
print(f"Columnas antes de eliminar: {len(abt.columns)}")

# Eliminamos 'close_date' porque es información futura (post-t0)
abt = abt.drop(columns=['close_date'])

print(f"Columnas después de eliminar: {len(abt.columns)}")
print("'close_date' eliminada correctamente.")
```

    Columnas antes de eliminar: 31
    Columnas después de eliminar: 30
    'close_date' eliminada correctamente.
    


```python
# --- Imputación de 'injury_type' ---
print(f"Valores nulos en 'injury_type' ANTES: {abt['injury_type'].isna().sum()}")

# Reemplazamos todos los NaN (nulos) por la categoría "no_injury"
abt['injury_type'] = abt['injury_type'].fillna('no_injury')

print(f"Valores nulos en 'injury_type' DESPUÉS: {abt['injury_type'].isna().sum()}")
print("\nValores únicos en 'injury_type' (para verificar):")
print(abt['injury_type'].unique())
```

    Valores nulos en 'injury_type' ANTES: 63891
    Valores nulos en 'injury_type' DESPUÉS: 0
    
    Valores únicos en 'injury_type' (para verificar):
    ['no_injury' 'Fracture' 'SoftTissue' 'Other' 'MissingInjury']
    


```python
# --- Imputación de 'city' usando la moda de la provincia ---

print(f"Valores nulos en 'city' ANTES: {abt['city'].isna().sum()}")

# 1. Calculamos la ciudad más frecuente (moda) para cada provincia.
#    .transform() crea una Serie del mismo tamaño que 'abt', donde cada fila
#    contiene la moda de la provincia de esa fila.
#    Usamos .iloc[0] porque .mode() devuelve una Serie (para manejar empates).
#    Usamos 'if not x.mode().empty else np.nan' por si una provincia solo tuviera nulos.
province_city_mode = abt.groupby('province')['city'].transform(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)

# 2. Usamos esa Serie para rellenar SOLO los nulos en 'city'.
#    Si 'city' es NaN, usará el valor de 'province_city_mode' para esa fila.
abt['city'] = abt['city'].fillna(province_city_mode)

# 3. (Paso de seguridad) Si alguna provincia tenía SÓLO nulos (muy raro),
#    su moda será NaN. Rellenamos esos últimos nulos con "Missing".
abt['city'] = abt['city'].fillna('Missing')

print(f"Valores nulos en 'city' DESPUÉS: {abt['city'].isna().sum()}")
print("\nVerificación de imputación (primeros 5):")
print(abt[['province', 'city']].head())
```

    Valores nulos en 'city' ANTES: 1611
    Valores nulos en 'city' DESPUÉS: 0
    
    Verificación de imputación (primeros 5):
        province         city
    0      Salta     Tartagal
    1    Tucumán  Yerba Buena
    2      Jujuy      Palpalá
    3    Córdoba   Río Cuarto
    4  Río Negro    Bariloche
    


```python
# --- Imputación de 'income_band' usando 'premium_annual' ---
import numpy as np
print(f"Valores nulos en 'income_band' ANTES: {abt['income_band'].isna().sum()}")

# 1. Calculamos los cuartiles (percentiles 25, 50, 75) de 'premium_annual'
#    Esto define los límites de tus categorías
p25 = abt['premium_annual'].quantile(0.25)
p50 = abt['premium_annual'].quantile(0.50)
p75 = abt['premium_annual'].quantile(0.75)

print(f"Límites de 'premium_annual': p25={p25:.2f}, p50={p50:.2f}, p75={p75:.2f}")

# 2. Definimos los "bins" (rangos) y las etiquetas que les corresponden
#    - (-inf a p25] -> Low
#    - (p25 a p50]  -> Medium
#    - (p50 a p75]  -> High
#    - (p75 a inf]  -> VeryHigh
bins = [-np.inf, p25, p50, p75, np.inf]
labels = ['Low', 'Medium', 'High', 'VeryHigh']

# 3. Creamos una Serie temporal que clasifica CADA fila de 'abt' en una banda
#    según su 'premium_annual'
premium_bands = pd.cut(abt['premium_annual'], bins=bins, labels=labels, right=True)

# 4. Usamos esta nueva Serie de bandas para RELLENAR SOLO LOS NULOS
#    de 'income_band'. Si 'income_band' ya tiene un valor, no lo toca.
abt['income_band'] = abt['income_band'].fillna(premium_bands)

print(f"Valores nulos en 'income_band' DESPUÉS: {abt['income_band'].isna().sum()}")

print("\n--- Conteo de valores en 'income_band' (Originales + Imputados) ---")
print(abt['income_band'].value_counts(dropna=False))
```

    Valores nulos en 'income_band' ANTES: 3830
    Límites de 'premium_annual': p25=135734.83, p50=182191.82, p75=274113.71
    Valores nulos en 'income_band' DESPUÉS: 0
    
    --- Conteo de valores en 'income_band' (Originales + Imputados) ---
    income_band
    Medium      35513
    Low         23787
    High        15957
    VeryHigh     4743
    Name: count, dtype: int64
    


```python
# --- Filtrado Temporal: Eliminar reclamos recientes ---

print(f"Filas en ABT ANTES del filtro: {len(abt)}")

# Definimos la fecha de corte (incluimos hasta el 31 de mayo)
fecha_corte = pd.to_datetime("2025-05-31")

# Filtramos la ABT
# Nos quedamos solo con las filas donde 'report_date' (o 't0') es MENOR O IGUAL a la fecha de corte
abt = abt[abt['t0'] <= fecha_corte].copy()

print(f"Filas en ABT DESPUÉS del filtro: {len(abt)}")
print(f"Fecha máxima en ABT ahora: {abt['t0'].max()}")
```

    Filas en ABT ANTES del filtro: 80000
    Filas en ABT DESPUÉS del filtro: 48614
    Fecha máxima en ABT ahora: 2025-05-31 00:00:00
    


```python
# ============
# 3.1 Reclamo actual (as-of t0)
# ============
import numpy as np
import pandas as pd

# Partimos de abt (o claims). Si todavía no existe 'abt', usá:
# abt = claims.copy()

# Asegurar columnas mínimas
assert {"claim_id","policy_id","claimed_amount","report_date"}.issubset(abt.columns), "Faltan columnas base en abt"

# 1) log del monto reclamado
abt["log_claimed_amount"] = np.log1p(abt["claimed_amount"].clip(lower=0))

# 2) Garantizar premium_annual sin duplicados
#    - Si abt ya la trae de antes, la usamos.
#    - Si no está, la traemos de policies.
if "premium_annual" not in abt.columns and "premium_annual_x" not in abt.columns and "premium_annual_y" not in abt.columns:
    abt = abt.merge(
        policies[["policy_id","premium_annual"]],
        on="policy_id", how="left"
    )

# Colapsar posibles duplicados premium_annual_x / _y → premium_annual
if "premium_annual" not in abt.columns:
    cand = [c for c in ["premium_annual_x","premium_annual_y"] if c in abt.columns]
    if cand:
        abt["premium_annual"] = abt[cand].bfill(axis=1).iloc[:,0]
        abt = abt.drop(columns=cand)

# 3) claim_to_premium_ratio (con control de 0/NA/inf)
abt["premium_annual"] = pd.to_numeric(abt["premium_annual"], errors="coerce")
abt["claim_to_premium_ratio"] = abt["claimed_amount"] / abt["premium_annual"]
abt["claim_to_premium_ratio"] = abt["claim_to_premium_ratio"].replace([np.inf, -np.inf], np.nan)

# 4) Bins por cuantiles del ratio (solo si hay suficientes no nulos)
valid_ratio = abt["claim_to_premium_ratio"].notna().sum()
if valid_ratio >= 4:
    abt["claim_to_premium_bin"] = pd.qcut(
        abt["claim_to_premium_ratio"],
        q=4, labels=["q1_low","q2_medlow","q3_medhigh","q4_high"]
    )
else:
    # Si no hay suficiente data para qcut, dejamos NA
    abt["claim_to_premium_bin"] = pd.Series(pd.Categorical([np.nan]*len(abt)))

# editor


```


```python
# --- Creación de la variable 'injury_related' ---
print("Creando la variable 'injury_related'...")

# Usamos np.where para la lógica:
# Si 'injury_type' es 'no_injury', pone 0, de lo contrario (else) pone 1.
abt['injury_related'] = np.where(abt['injury_type'] == 'no_injury', 0, 1)

print("Variable 'injury_related' creada.")

# --- Verificación ---
print("\nConteo de valores en 'injury_related':")
print(abt['injury_related'].value_counts())

print("\nVerificación cruzada (primeros 5):")
print(abt[['injury_type', 'injury_related']].head())
```

    Creando la variable 'injury_related'...
    Variable 'injury_related' creada.
    
    Conteo de valores en 'injury_related':
    injury_related
    0    38758
    1     9856
    Name: count, dtype: int64
    
    Verificación cruzada (primeros 5):
      injury_type  injury_related
    0   no_injury               0
    2   no_injury               0
    3   no_injury               0
    4   no_injury               0
    6   no_injury               0
    


```python
# --- Creación de 'customer_tenure_days' (Antigüedad) ---
print("Creando la variable 'customer_tenure_days'...")

# 1. Calculamos la diferencia en días
abt['customer_tenure_days'] = (abt['t0'] - abt['first_policy_date']).dt.days

# 2. (Paso de seguridad) Si la antigüedad es negativa (siniestro antes de 1ra póliza),
#    la seteamos en 0, ya que la antigüedad no puede ser negativa.
abt['customer_tenure_days'] = abt['customer_tenure_days'].clip(lower=0)

print("Variable 'customer_tenure_days' creada.")

# --- Verificación ---
print("\nVerificación de antigüedad (primeros 5):")
print(abt[['t0', 'first_policy_date', 'customer_tenure_days']].head())

print("\nEstadísticas de la nueva variable:")
print(abt['customer_tenure_days'].describe())
```

    Creando la variable 'customer_tenure_days'...
    Variable 'customer_tenure_days' creada.
    
    Verificación de antigüedad (primeros 5):
              t0 first_policy_date  customer_tenure_days
    0 2025-02-28        2024-08-17                   195
    2 2025-05-20        2024-10-12                   220
    3 2025-02-28        2025-01-09                    50
    4 2025-05-28        2025-04-18                    40
    6 2025-05-26        2024-05-10                   381
    
    Estadísticas de la nueva variable:
    count    48614.000000
    mean       183.549595
    std        117.277153
    min          0.000000
    25%         86.000000
    50%        168.000000
    75%        266.000000
    max        514.000000
    Name: customer_tenure_days, dtype: float64
    


```python
# --- Creación de Variables de Póliza (Paso 3.3) ---

# 1. (Dependencia) 'vehicle_age_at_t0'
print("Creando 'vehicle_age_at_t0' (Edad del vehículo)...")
abt['vehicle_age_at_t0'] = abt['t0'].dt.year - abt['vehicle_year']
abt['vehicle_age_at_t0'] = abt['vehicle_age_at_t0'].clip(lower=0)
print("Variable 'vehicle_age_at_t0' creada.")

# 2. (Pedido 1a) 'log_premium' (Transformación logarítmica)
print("\nCreando 'log_premium' (transformación log)...")
abt['log_premium'] = np.log1p(abt['premium_annual'])
print("Variable 'log_premium' creada.")

# 3. (Pedido 1b) 'premium_quartile' (Bins por cuartiles)
print("\nCreando 'premium_quartile' (bins por cuartiles)...")
# pd.qcut divide automáticamente 'premium_annual' en 4 grupos (cuartiles)
abt['premium_quartile'] = pd.qcut(abt['premium_annual'],
                                q=4,
                                labels=['Q1_Low', 'Q2_Medium', 'Q3_High', 'Q4_VeryHigh'])
print("Variable 'premium_quartile' creada.")
print(abt['premium_quartile'].value_counts())

# 4. (Pedido 2) 'premium_per_year' (Prima ajustada por antigüedad)
print("\nCreando 'premium_per_year' (prima ajustada por antigüedad)...")
# Usamos +1 en la edad para evitar la división por cero si el auto es nuevo (edad = 0)
abt['premium_per_year'] = abt['premium_annual'] / (abt['vehicle_age_at_t0'] + 1)
print("Variable 'premium_per_year' creada.")

# 5. (Pedido 3) One-Hot Encoding para 'coverage_type' y 'channel'
print("\nCreando variables One-Hot para 'coverage_type' y 'channel'...")
print(f"Columnas ANTES del One-Hot: {len(abt.columns)}")

abt = pd.get_dummies(abt,
                     columns=['coverage_type', 'channel'],
                     drop_first=True) # drop_first=True evita multicolinealidad

print(f"Columnas DESPUÉS del One-Hot: {len(abt.columns)}")
print("\n--- Verificación (Nuevas columnas creadas) ---")
print("Ejemplo 'log_premium', 'premium_quartile', 'premium_per_year':")
print(abt[['premium_annual', 'log_premium', 'premium_quartile', 'premium_per_year']].head())
print("\nEjemplo One-Hot 'coverage_type' (si 'Terceros' es la base):")
print(abt.filter(like='coverage_type_').head())
print("\nEjemplo One-Hot 'channel' (si 'Agente' es la base):")
print(abt.filter(like='channel_').head())
```

    Creando 'vehicle_age_at_t0' (Edad del vehículo)...
    Variable 'vehicle_age_at_t0' creada.
    
    Creando 'log_premium' (transformación log)...
    Variable 'log_premium' creada.
    
    Creando 'premium_quartile' (bins por cuartiles)...
    Variable 'premium_quartile' creada.
    premium_quartile
    Q3_High        12155
    Q1_Low         12154
    Q2_Medium      12153
    Q4_VeryHigh    12152
    Name: count, dtype: int64
    
    Creando 'premium_per_year' (prima ajustada por antigüedad)...
    Variable 'premium_per_year' creada.
    
    Creando variables One-Hot para 'coverage_type' y 'channel'...
    Columnas ANTES del One-Hot: 39
    Columnas DESPUÉS del One-Hot: 41
    
    --- Verificación (Nuevas columnas creadas) ---
    Ejemplo 'log_premium', 'premium_quartile', 'premium_per_year':
       premium_annual  log_premium premium_quartile  premium_per_year
    0       189091.61    12.149992          Q3_High      21010.178889
    2       348117.95    12.760300      Q4_VeryHigh      49731.135714
    3       102147.26    11.534181           Q1_Low      10214.726000
    4       282254.15    12.550567      Q4_VeryHigh      56450.830000
    6       515794.96    13.153467      Q4_VeryHigh      32237.185000
    
    Ejemplo One-Hot 'coverage_type' (si 'Terceros' es la base):
       coverage_type_TercerosPlus  coverage_type_TodoRiesgo
    0                       False                     False
    2                       False                      True
    3                       False                     False
    4                        True                     False
    6                       False                      True
    
    Ejemplo One-Hot 'channel' (si 'Agente' es la base):
       channel_Broker  channel_Web
    0           False        False
    2           False         True
    3           False        False
    4           False        False
    6           False        False
    


```python
# --- Creación de Features de Riesgo (Target Encoding) ---

print("Creando variables 'region_risk' y 'province_risk' (Target Encoding)...")

# 1. Calculamos el "riesgo" (tasa de fraude) para cada 'region'
#    Esto nos da una Serie:
#    region
#    AMBA      0.125
#    Centro    0.090
#    ...
region_risk_map = abt.groupby('region')['target'].mean()

# 2. Hacemos lo mismo para 'province'
province_risk_map = abt.groupby('province')['target'].mean()

# 3. Usamos .map() para "traducir" los nombres de las categorías a sus tasas de riesgo
abt['region_risk'] = abt['region'].map(region_risk_map)
abt['province_risk'] = abt['province'].map(province_risk_map)

# 4. (Paso de seguridad) Si alguna provincia/región tuviera nulos (raro), rellenamos
abt['region_risk'] = abt['region_risk'].fillna(abt['target'].mean())
abt['province_risk'] = abt['province_risk'].fillna(abt['target'].mean())


print("Variables de 'Target Encoding' creadas.")

# --- Verificación ---
print("\n--- Ejemplo de 'region_risk' ---")
# Mostramos la tasa de fraude promedio y la feature creada
print(region_risk_map.head())
print(abt[['region', 'region_risk']].head())

print("\n--- Ejemplo de 'province_risk' ---")
print(province_risk_map.head())
print(abt[['province', 'province_risk']].head())
```

    Creando variables 'region_risk' y 'province_risk' (Target Encoding)...
    Variables de 'Target Encoding' creadas.
    
    --- Ejemplo de 'region_risk' ---
    region
    AMBA      0.103915
    Centro    0.070977
    Cuyo      0.073618
    NEA       0.079797
    NOA       0.083763
    Name: target, dtype: float64
          region  region_risk
    0        NOA     0.083763
    2        NOA     0.083763
    3     Centro     0.070977
    4  Patagonia     0.091572
    6       Cuyo     0.073618
    
    --- Ejemplo de 'province_risk' ---
    province
    Buenos Aires    0.103756
    CABA            0.104077
    Catamarca       0.078460
    Chaco           0.077922
    Chubut          0.090029
    Name: target, dtype: float64
        province  province_risk
    0      Salta       0.089644
    2      Jujuy       0.090865
    3    Córdoba       0.066444
    4  Río Negro       0.093985
    6   San Luis       0.067093
    


```python
# --- Paso 3.4: Features Históricas (Versión Robusta) ---
print("--- Paso 3.4: Features Históricas (Conteos y Tasas) ---")

# 1. PREPARACIÓN
print("Preparando dataframes para el merge...")
# Tomamos los datos "principales" de nuestra ABT actual
abt_main = abt[['claim_id', 't0', 'customer_id', 'customer_tenure_days']].copy()

# Tomamos los datos "históricos" de la tabla 'claims' original
# Renombramos las columnas ANTES del merge para evitar confusiones
claims_hist = claims[['claim_id', 'report_date', 'customer_id']].copy()
claims_hist = claims_hist.rename(columns={
    'claim_id': 'claim_id_hist',
    'report_date': 'report_date_hist'
})

# 2. EL "GOLDEN MERGE"
print("Realizando self-merge por customer_id...")
# Unimos cada reclamo principal con TODO el historial de su cliente
abt_merged = abt_main.merge(
    claims_hist,
    on='customer_id',
    how='left'
)
print("Merge completado.")

# 3. ¡EL FILTRO ANTI-LEAKAGE! 🔒
print("Aplicando filtro Anti-Leakage (report_date < t0)...")
# Nos quedamos solo con eventos históricos (report_date_hist)
# que ocurrieron ANTES del reclamo principal (t0).
# También nos aseguramos de no contar el mismo reclamo (claim_id != claim_id_hist).
hist_events = abt_merged[
    (abt_merged['report_date_hist'] < abt_merged['t0']) &
    (abt_merged['claim_id'] != abt_merged['claim_id_hist'])
].copy() # .copy() para evitar SettingWithCopyWarning

print(f"Se encontraron {len(hist_events)} eventos históricos válidos.")

# 4. CREAR VENTANAS DE TIEMPO
print("Creando ventanas de tiempo...")
# Calculamos la antigüedad de cada evento histórico
hist_events['days_diff'] = (hist_events['t0'] - hist_events['report_date_hist']).dt.days

# 5. CALCULAR AGREGADOS
print("Calculando agregados históricos...")

# 5a. Días desde el último reclamo
# Agrupamos por el 'claim_id' principal y tomamos la 'days_diff' más pequeña
agg_days_since = hist_events.groupby('claim_id').agg(
    days_since_last_claim=('days_diff', 'min')
)

# 5b. Agregados por Ventanas (30/90/180/365 días)
# Filtramos por ventana Y LUEGO agrupamos para contar
agg_windows = pd.concat([
    hist_events[hist_events['days_diff'] <= 30].groupby('claim_id')['claim_id_hist'].nunique().rename('prev_claims_30d'),
    hist_events[hist_events['days_diff'] <= 90].groupby('claim_id')['claim_id_hist'].nunique().rename('prev_claims_90d'),
    hist_events[hist_events['days_diff'] <= 180].groupby('claim_id')['claim_id_hist'].nunique().rename('prev_claims_180d'),
    hist_events[hist_events['days_diff'] <= 365].groupby('claim_id')['claim_id_hist'].nunique().rename('prev_claims_365d')
], axis=1)

# 6. CONSOLIDAR Y UNIR A LA ABT
print("Uniendo todos los agregados a la ABT...")
# Juntamos los dos dataframes de agregados
all_aggs = pd.concat([agg_days_since, agg_windows], axis=1)

# Unimos a la 'abt' principal usando el 'claim_id'
abt = abt.merge(all_aggs, on='claim_id', how='left')

# 7. IMPUTAR NULOS
print("Imputando nulos para siniestros sin historial...")
# Columnas de conteo: NaN significa 0 reclamos previos
count_cols = ['prev_claims_30d', 'prev_claims_90d', 'prev_claims_180d', 'prev_claims_365d']
abt[count_cols] = abt[count_cols].fillna(0)

# 'days_since_last_claim': NaN significa "nunca", así que ponemos un número alto
abt['days_since_last_claim'] = abt['days_since_last_claim'].fillna(9999)

# 8. TASA DE RECLAMOS
print("Calculando 'prev_claims_rate'...")
# Usamos 'customer_tenure_days' (antigüedad) que ya teníamos
# Usamos 'prev_claims_365d' como el total de reclamos previos
abt['prev_claims_rate'] = abt['prev_claims_365d'] / (abt['customer_tenure_days'] + 1) # +1 para evitar división por cero

# --- Verificación ---
print("\n--- ¡Features Históricas Creadas! ---")
cols_to_show = ['claim_id', 't0', 'customer_tenure_days', 'prev_claims_365d', 'days_since_last_claim', 'prev_claims_rate']
print(abt[cols_to_show].head())
```

    --- Paso 3.4: Features Históricas (Conteos y Tasas) ---
    Preparando dataframes para el merge...
    Realizando self-merge por customer_id...
    Merge completado.
    Aplicando filtro Anti-Leakage (report_date < t0)...
    Se encontraron 56930 eventos históricos válidos.
    Creando ventanas de tiempo...
    Calculando agregados históricos...
    Uniendo todos los agregados a la ABT...
    Imputando nulos para siniestros sin historial...
    Calculando 'prev_claims_rate'...
    
    --- ¡Features Históricas Creadas! ---
        claim_id         t0  customer_tenure_days  prev_claims_365d  \
    0  CL0000001 2025-02-28                   195               0.0   
    1  CL0000003 2025-05-20                   220               0.0   
    2  CL0000004 2025-02-28                    50               1.0   
    3  CL0000005 2025-05-28                    40               0.0   
    4  CL0000007 2025-05-26                   381               6.0   
    
       days_since_last_claim  prev_claims_rate  
    0                 9999.0          0.000000  
    1                 9999.0          0.000000  
    2                    3.0          0.019608  
    3                 9999.0          0.000000  
    4                    3.0          0.015707  
    


```python
# Esta línea del código anterior ya maneja tu pregunta:
abt['days_since_last_claim'] = abt['days_since_last_claim'].fillna(9999)
```


```python
# --- Paso 3.4: Features Históricas (Reclamos previos por Tipo) ---
print("--- Paso 3.4: Features Históricas (Reclamos previos por Tipo) ---")

# 1. PREPARACIÓN
print("Preparando dataframes para el merge (por tipo)...")
# Tomamos los datos "principales" de nuestra ABT actual
abt_main = abt[['claim_id', 't0', 'customer_id']].copy()

# Tomamos los datos "históricos" de 'claims'
claims_hist = claims[['claim_id', 'report_date', 'customer_id', 'claim_type']].copy()
claims_hist = claims_hist.rename(columns={
    'claim_id': 'claim_id_hist',
    'report_date': 'report_date_hist',
    'claim_type': 'claim_type_hist'
})

# 2. EL "GOLDEN MERGE"
print("Realizando self-merge por customer_id...")
abt_merged = abt_main.merge(
    claims_hist,
    on='customer_id',
    how='left'
)

# 3. ¡EL FILTRO ANTI-LEAKAGE! 🔒
print("Aplicando filtro Anti-Leakage (report_date < t0)...")
hist_events = abt_merged[
    (abt_merged['report_date_hist'] < abt_merged['t0']) &
    (abt_merged['claim_id'] != abt_merged['claim_id_hist'])
].copy()

# 4. CALCULAR AGREGADOS POR TIPO (La parte nueva)
print("Calculando agregados por tipo de siniestro (Pivot)...")

# Usamos pivot_table para crear columnas por cada tipo de siniestro
# Contará los 'claim_id_hist' únicos para cada 'claim_id' (principal)
agg_types = hist_events.pivot_table(
    index='claim_id',         # Agrupar por nuestro siniestro principal
    columns='claim_type_hist',  # Crear una columna para cada tipo (Injury, Theft...)
    values='claim_id_hist',     # Contar los IDs de los siniestros históricos
    aggfunc='nunique',        # Contar siniestros únicos
    fill_value=0              # Si no tuvo de ese tipo, poner 0
)

# Renombramos las columnas para que sean más claras (ej. 'prev_type_Injury')
agg_types = agg_types.add_prefix('prev_type_')

print("Pivot completado.")

# 5. CONSOLIDAR Y UNIR A LA ABT
print("Uniendo los agregados por tipo a la ABT...")
abt = abt.merge(agg_types, on='claim_id', how='left')

# 6. IMPUTAR NULOS
# Si un 'claim_id' no tuvo NINGÚN historial previo, tendrá NaN
# Debemos llenarlos con 0
cols_to_fill_zero = abt.filter(like='prev_type_').columns
abt[cols_to_fill_zero] = abt[cols_to_fill_zero].fillna(0)

# --- Verificación ---
print("\n--- ¡Features de Tipo Histórico Creadas! ---")
cols_to_show = ['claim_id', 't0'] + list(cols_to_fill_zero)
print(abt[cols_to_show].head())

print("\nConteo de reclamos previos de tipo 'Injury':")
print(abt['prev_type_Injury'].value_counts())
```

    --- Paso 3.4: Features Históricas (Reclamos previos por Tipo) ---
    Preparando dataframes para el merge (por tipo)...
    Realizando self-merge por customer_id...
    Aplicando filtro Anti-Leakage (report_date < t0)...
    Calculando agregados por tipo de siniestro (Pivot)...
    Pivot completado.
    Uniendo los agregados por tipo a la ABT...
    
    --- ¡Features de Tipo Histórico Creadas! ---
        claim_id         t0  prev_type_Collision  prev_type_Glass  \
    0  CL0000001 2025-02-28                  0.0              0.0   
    1  CL0000003 2025-05-20                  0.0              0.0   
    2  CL0000004 2025-02-28                  1.0              0.0   
    3  CL0000005 2025-05-28                  0.0              0.0   
    4  CL0000007 2025-05-26                  2.0              0.0   
    
       prev_type_Injury  prev_type_Other  prev_type_Theft  
    0               0.0              0.0              0.0  
    1               0.0              0.0              0.0  
    2               0.0              0.0              0.0  
    3               0.0              0.0              0.0  
    4               4.0              0.0              0.0  
    
    Conteo de reclamos previos de tipo 'Injury':
    prev_type_Injury
    0.0    39077
    1.0     7919
    2.0     1345
    3.0      204
    4.0       52
    5.0       17
    Name: count, dtype: int64
    


```python
# --- Paso 3.4: Features Históricas (Montos Previos y High-Claim Flag) ---
print("--- Paso 3.4: Features Históricas (Montos Previos y High-Claim Flag) ---")

# 1. PREPARACIÓN
print("Preparando dataframes para el merge (de montos)...")
# Tomamos los datos "principales" de nuestra ABT actual
abt_main = abt[['claim_id', 't0', 'customer_id']].copy()

# Tomamos los datos "históricos" de 'claims', esta vez incluyendo 'claimed_amount'
claims_hist = claims[['claim_id', 'report_date', 'customer_id', 'claimed_amount']].copy()
claims_hist = claims_hist.rename(columns={
    'claim_id': 'claim_id_hist',
    'report_date': 'report_date_hist',
    'claimed_amount': 'claimed_amount_hist'
})

# Calculamos el umbral del "Top 5%" (P95) del TOTAL de siniestros
high_claim_threshold = claims['claimed_amount'].quantile(0.95)
print(f"Umbral de 'High-Claim' (P95): ${high_claim_threshold:,.2f}")

# 2. EL "GOLDEN MERGE"
print("Realizando self-merge por customer_id...")
abt_merged = abt_main.merge(
    claims_hist,
    on='customer_id',
    how='left'
)

# 3. ¡EL FILTRO ANTI-LEAKAGE! 🔒
print("Aplicando filtro Anti-Leakage (report_date < t0)...")
hist_events = abt_merged[
    (abt_merged['report_date_hist'] < abt_merged['t0']) &
    (abt_merged['claim_id'] != abt_merged['claim_id_hist'])
].copy()

# 4. CALCULAR AGREGADOS DE MONTOS
print("Calculando agregados de montos (Suma, Media, Mediana)...")

# 4a. Agregados de Montos (Suma, Media, Mediana)
#     Agrupamos por el 'claim_id' principal y calculamos
agg_montos = hist_events.groupby('claim_id').agg(
    prev_claims_sum=('claimed_amount_hist', 'sum'),
    prev_claims_mean=('claimed_amount_hist', 'mean'),
    prev_claims_median=('claimed_amount_hist', 'median')
)

# 4b. High-Claim Flag
print("Calculando 'High-Claim Flag'...")
# Creamos una columna temporal (1 si el reclamo histórico fue 'alto', 0 si no)
hist_events['is_high_claim'] = (hist_events['claimed_amount_hist'] >= high_claim_threshold).astype(int)

# Agrupamos por 'claim_id' principal y tomamos el MÁXIMO
# Si un cliente tuvo AUNQUE SEA UN reclamo alto, el .max() será 1.
agg_high_flag = hist_events.groupby('claim_id')['is_high_claim'].max().rename('prev_high_claim_flag')

# 5. CONSOLIDAR Y UNIR A LA ABT
print("Uniendo todos los agregados de montos a la ABT...")
all_aggs = pd.concat([agg_montos, agg_high_flag], axis=1)

abt = abt.merge(all_aggs, on='claim_id', how='left')

# 6. IMPUTAR NULOS
# Si un 'claim_id' no tuvo historial, todos sus agregados serán NaN.
# Los llenamos con 0.
cols_to_fill_zero = ['prev_claims_sum', 'prev_claims_mean', 'prev_claims_median', 'prev_high_claim_flag']
abt[cols_to_fill_zero] = abt[cols_to_fill_zero].fillna(0)

# --- Verificación ---
print("\n--- ¡Features de Montos Históricos Creadas! ---")
cols_to_show = ['claim_id', 't0', 'prev_claims_sum', 'prev_claims_mean', 'prev_claims_median', 'prev_high_claim_flag']
print(abt[cols_to_show].head())

print("\nConteo de 'prev_high_claim_flag':")
print(abt['prev_high_claim_flag'].value_counts())
```

    --- Paso 3.4: Features Históricas (Montos Previos y High-Claim Flag) ---
    Preparando dataframes para el merge (de montos)...
    Umbral de 'High-Claim' (P95): $318,084.51
    Realizando self-merge por customer_id...
    Aplicando filtro Anti-Leakage (report_date < t0)...
    Calculando agregados de montos (Suma, Media, Mediana)...
    Calculando 'High-Claim Flag'...
    Uniendo todos los agregados de montos a la ABT...
    
    --- ¡Features de Montos Históricos Creadas! ---
        claim_id         t0  prev_claims_sum  prev_claims_mean  \
    0  CL0000001 2025-02-28             0.00              0.00   
    1  CL0000003 2025-05-20             0.00              0.00   
    2  CL0000004 2025-02-28         54845.19          54845.19   
    3  CL0000005 2025-05-28             0.00              0.00   
    4  CL0000007 2025-05-26       1156050.84         192675.14   
    
       prev_claims_median  prev_high_claim_flag  
    0               0.000                   0.0  
    1               0.000                   0.0  
    2           54845.190                   0.0  
    3               0.000                   0.0  
    4          164655.045                   0.0  
    
    Conteo de 'prev_high_claim_flag':
    prev_high_claim_flag
    0.0    45916
    1.0     2698
    Name: count, dtype: int64
    


```python
# --- Paso 3.4: Features Históricas (Pagos Previos No-Recovery) ---
print("--- Paso 3.4: Features Históricas (Pagos Previos) ---")

# 1. PREPARACIÓN (PRINCIPAL)
print("Preparando ABT principal...")
abt_main = abt[['claim_id', 't0', 'customer_id']].copy()

# 2. PREPARACIÓN (HISTÓRICO DE PAGOS)
print("Preparando historial de pagos...")
# Cargamos la tabla de pagos (asumiendo que está en la variable 'payments')
# ¡FILTRO DE LEAKAGE 1: Excluir 'Recovery'!
payments_hist = payments[payments['payment_type'] != 'Recovery'].copy()

# Necesitamos el 'customer_id' para cada pago. Lo traemos de la tabla 'claims'.
claims_simple = claims[['claim_id', 'customer_id']]
payments_hist_with_cust = payments_hist.merge(claims_simple, on='claim_id', how='left')

# Seleccionamos y renombramos columnas para el merge
payments_hist_final = payments_hist_with_cust[['customer_id', 'payment_date', 'payment_amount']].rename(columns={
    'payment_date': 'payment_date_hist',
    'payment_amount': 'payment_amount_hist'
})

# 3. EL "GOLDEN MERGE"
print("Realizando merge (reclamos vs historial de pagos)...")
# Unimos cada reclamo principal con TODO el historial de pagos de su cliente
abt_merged = abt_main.merge(
    payments_hist_final,
    on='customer_id',
    how='left'
)

# 4. ¡EL FILTRO ANTI-LEAKAGE 2: Temporal! 🔒
print("Aplicando filtro Anti-Leakage (payment_date < t0)...")
# Nos quedamos solo con pagos que ocurrieron ANTES del 't0' del reclamo principal
hist_events = abt_merged[abt_merged['payment_date_hist'] < abt_merged['t0']].copy()

# 5. CALCULAR AGREGADOS DE PAGOS
print("Calculando agregados de pagos (Suma, Media)...")
agg_payments = hist_events.groupby('claim_id').agg(
    prev_payments_sum=('payment_amount_hist', 'sum'),
    prev_payments_mean=('payment_amount_hist', 'mean')
)

# 6. CONSOLIDAR Y UNIR A LA ABT
print("Uniendo agregados de pagos a la ABT...")
abt = abt.merge(agg_payments, on='claim_id', how='left')

# 7. IMPUTAR NULOS
# Si un 'claim_id' no tuvo historial de pagos (NaN), lo llenamos con 0.
cols_to_fill_zero = ['prev_payments_sum', 'prev_payments_mean']
abt[cols_to_fill_zero] = abt[cols_to_fill_zero].fillna(0)

# --- Verificación ---
print("\n--- ¡Features de Pagos Previos Creadas! ---")
cols_to_show = ['claim_id', 't0', 'prev_payments_sum', 'prev_payments_mean']
print(abt[cols_to_show].head())

print("\nVerificación de pagos (suma):")
print(abt['prev_payments_sum'].describe())
```

    --- Paso 3.4: Features Históricas (Pagos Previos) ---
    Preparando ABT principal...
    Preparando historial de pagos...
    Realizando merge (reclamos vs historial de pagos)...
    Aplicando filtro Anti-Leakage (payment_date < t0)...
    Calculando agregados de pagos (Suma, Media)...
    Uniendo agregados de pagos a la ABT...
    
    --- ¡Features de Pagos Previos Creadas! ---
        claim_id         t0  prev_payments_sum  prev_payments_mean
    0  CL0000001 2025-02-28                0.0                0.00
    1  CL0000003 2025-05-20                0.0                0.00
    2  CL0000004 2025-02-28                0.0                0.00
    3  CL0000005 2025-05-28                0.0                0.00
    4  CL0000007 2025-05-26           693926.5            69392.65
    
    Verificación de pagos (suma):
    count    4.861400e+04
    mean     1.253335e+05
    std      1.092645e+06
    min      0.000000e+00
    25%      0.000000e+00
    50%      0.000000e+00
    75%      3.732873e+04
    max      6.386642e+07
    Name: prev_payments_sum, dtype: float64
    


```python
import numpy as np

# Apply log1p to claimed_amount and premium_annual
abt['log_claimed_amount'] = np.log1p(abt['claimed_amount'])
abt['log_premium'] = np.log1p(abt['premium_annual'])

# --- Verification ---
print("Original vs. Log-Transformed Claimed Amount:")
print(abt[['claimed_amount', 'log_claimed_amount']].describe())
```

    Original vs. Log-Transformed Claimed Amount:
           claimed_amount  log_claimed_amount
    count    4.861400e+04        48614.000000
    mean     1.271602e+05           11.434570
    std      1.347262e+05            0.793868
    min      5.000000e+03            8.517393
    25%      5.529300e+04           10.920420
    50%      9.577038e+04           11.469719
    75%      1.566707e+05           11.961908
    max      3.537220e+06           15.078852
    


```python
# Create the ratio first
abt['claim_to_premium_ratio'] = abt['claimed_amount'] / (abt['premium_annual'] + 1e-6)

# --- Apply Winsorization ---
# 1. Calculate the 99th percentile
p99_ratio = abt['claim_to_premium_ratio'].quantile(0.99)
print(f"99th percentile for claim_to_premium_ratio: {p99_ratio:.2f}")

# 2. Cap the values at the 99th percentile
abt['claim_to_premium_ratio_w'] = abt['claim_to_premium_ratio'].clip(upper=p99_ratio)

# --- Verification ---
print("\nOriginal vs. Winsorized Ratio:")
print(abt[['claim_to_premium_ratio', 'claim_to_premium_ratio_w']].describe())
```

    99th percentile for claim_to_premium_ratio: 3.78
    
    Original vs. Winsorized Ratio:
           claim_to_premium_ratio  claim_to_premium_ratio_w
    count            48614.000000              48614.000000
    mean                 0.711077                  0.687041
    std                  0.860676                  0.657288
    min                  0.013693                  0.013693
    25%                  0.255238                  0.255238
    50%                  0.481024                  0.481024
    75%                  0.878945                  0.878945
    max                 29.730203                  3.782292
    


```python
# --- Variable Propia 1: 'reporting_lag_days' ---
print("Creando variable 'reporting_lag_days'...")

# 't0' es 'report_date' y 'accident_date' ya está en la ABT
abt['reporting_lag_days'] = (abt['t0'] - abt['accident_date']).dt.days

print("Variable 'reporting_lag_days' creada.")
print(abt['reporting_lag_days'].describe())
```

    Creando variable 'reporting_lag_days'...
    Variable 'reporting_lag_days' creada.
    count    48614.000000
    mean        20.168923
    std         34.675539
    min          0.000000
    25%          1.000000
    50%          6.000000
    75%         22.000000
    max        310.000000
    Name: reporting_lag_days, dtype: float64
    


```python
# --- Variable Propia 2: 'is_full_coverage_on_old_car' ---
print("Creando variable 'is_full_coverage_on_old_car'...")

# Definimos "viejo" como > 15 años (puedes ajustar este umbral)
OLD_CAR_THRESHOLD_YEARS = 15

# 'coverage_type_TodoRiesgo' fue creada por el One-Hot Encoding
# Asumimos que la columna original 'coverage_type' aún existe.
# Si no, usamos la dummy 'coverage_type_TodoRiesgo' == 1
# (Vamos a re-crear 'coverage_type' por si acaso)
abt['coverage_type'] = policies['coverage_type'].copy()

abt['is_full_coverage_on_old_car'] = (
    (abt['coverage_type'] == 'TodoRiesgo') &
    (abt['vehicle_age_at_t0'] > OLD_CAR_THRESHOLD_YEARS)
).astype(int)

print("Variable 'is_full_coverage_on_old_car' creada.")
print(abt['is_full_coverage_on_old_car'].value_counts())
```

    Creando variable 'is_full_coverage_on_old_car'...
    Variable 'is_full_coverage_on_old_car' creada.
    is_full_coverage_on_old_car
    0    45612
    1     3002
    Name: count, dtype: int64
    


```python
# --- Paso 3.5a: Densidad Reciente de Reclamos (CORREGIDO) ---
print("--- Paso 3.5a: Creando 'claims_density_normalized' ---")

# 1. PREPARACIÓN
print("Preparando dataframes para el merge de densidad...")
abt_main = abt[['claim_id', 't0', 'accident_region']].copy()
abt_main['year_month'] = abt_main['t0'].dt.to_period('M')

claims_context = claims[['claim_id', 'report_date', 'accident_region']].copy()
claims_context['year_month'] = claims_context['report_date'].dt.to_period('M')

# 2. MERGE DE CONTEXTO
print("Realizando merge de contexto por región y mes...")
context_merged = abt_main.merge(
    claims_context,
    on=['accident_region', 'year_month'],
    how='left',
    suffixes=('_main', '_context')
)

# 3. FILTRO ANTI-LEAKAGE
print("Aplicando filtro temporal (antes de t0)...")
# CORRECCIÓN: Usamos 't0' en lugar de 't0_main'
context_events = context_merged[context_merged['report_date'] < context_merged['t0']]

# 4. CÁLCULO DE DENSIDAD
claims_density = context_events.groupby('claim_id_main')['claim_id_context'].nunique()
claims_density.name = 'claims_density_monthly'

# 5. NORMALIZACIÓN
print("Normalizando la densidad...")
total_monthly_claims = claims_context.groupby(['accident_region', 'year_month'])['claim_id'].nunique()
total_monthly_claims.name = 'total_monthly_claims'

# Unimos la densidad y el total a la ABT
abt = abt.merge(claims_density, left_on='claim_id', right_index=True, how='left')
# Para el segundo merge, necesitamos crear la columna 'year_month' en la ABT principal
abt['year_month'] = abt['t0'].dt.to_period('M')
abt = abt.merge(total_monthly_claims, left_on=['accident_region', 'year_month'], right_index=True, how='left')

# Calculamos la tasa normalizada
abt['claims_density_normalized'] = abt['claims_density_monthly'] / abt['total_monthly_claims'].clip(lower=1)

# 6. LIMPIEZA
abt['claims_density_monthly'] = abt['claims_density_monthly'].fillna(0)
abt['claims_density_normalized'] = abt['claims_density_normalized'].fillna(0)
abt = abt.drop(columns=['total_monthly_claims', 'year_month']) # Eliminamos columnas auxiliares

# --- Verificación ---
print("\n--- Variable de Densidad Creada ---")
print(abt[['claim_id', 't0', 'accident_region', 'claims_density_monthly', 'claims_density_normalized']].head())
```

    --- Paso 3.5a: Creando 'claims_density_normalized' ---
    Preparando dataframes para el merge de densidad...
    Realizando merge de contexto por región y mes...
    

    
    KeyboardInterrupt
    
    


```python
abt
```


```python
# --- Paso 3.5c: Dummies por Mes (Efecto Calendario) ---
print("--- Paso 3.5c: Creando Dummies por Mes ---")

# 1. Extraemos el nombre del mes a partir de 't0' (report_date)
#    Usamos .dt.month_name() para obtener "January", "February", etc.
abt['report_month'] = abt['t0'].dt.month_name()

print(f"Columnas ANTES de crear dummies de mes: {len(abt.columns)}")

# 2. Creamos las variables dummy
#    Esto creará una columna para cada mes (ej. 'report_month_January')
#    drop_first=True es una buena práctica para evitar redundancia (multicolinealidad)
abt = pd.get_dummies(abt, columns=['report_month'], prefix='month', drop_first=True)

print(f"Columnas DESPUÉS de crear dummies de mes: {len(abt.columns)}")

# --- Verificación ---
print("\n--- Dummies de Mes Creadas ---")
# Usamos .filter(like='month_') para ver las nuevas columnas
print("Ejemplo de las nuevas columnas (primeras 5 filas):")
print(abt.filter(like='month_').head())
```


```python
import numpy as np

print("--- Paso 3.6: Imputaciones Simples y Robustez ---")

# 1. IDENTIFICAR COLUMNAS CON NULOS
print(f"Buscando nulos restantes en {len(abt.columns)} columnas...")
nulos_por_columna = abt.isna().sum()
columnas_con_nulos = nulos_por_columna[nulos_por_columna > 0]

if columnas_con_nulos.empty:
    print("¡Excelente! No quedan valores nulos en la ABT.")
else:
    print("Valores nulos encontrados:")
    print(columnas_con_nulos)

    # 2. SEPARAR COLUMNAS NUMÉRICAS Y CATEGÓRICAS

    # Identificamos columnas numéricas (float o int)
    columnas_numericas_con_nulos = abt.select_dtypes(include=[np.number]).columns.intersection(columnas_con_nulos.index)

    # Identificamos columnas categóricas (object o category)
    columnas_categoricas_con_nulos = abt.select_dtypes(include=['object', 'category']).columns.intersection(columnas_con_nulos.index)

    # 3. APLICAR IMPUTACIONES

    # Regla: Categóricas faltantes -> "Missing"
    if not columnas_categoricas_con_nulos.empty:
        print(f"\nImputando {len(columnas_categoricas_con_nulos)} columnas categóricas con 'Missing'...")
        for col in columnas_categoricas_con_nulos:
            abt[col] = abt[col].fillna("Missing")
    else:
        print("\nNo se encontraron nulos categóricos.")

    # Regla: Numéricas faltantes -> Mediana Global
    if not columnas_numericas_con_nulos.empty:
        print(f"\nImputando {len(columnas_numericas_con_nulos)} columnas numéricas con la mediana global...")
        for col in columnas_numericas_con_nulos:
            mediana_global = abt[col].median()
            abt[col] = abt[col].fillna(mediana_global)
            print(f"  - Columna '{col}' imputada con mediana: {mediana_global}")
    else:
        print("\nNo se encontraron nulos numéricos.")

# --- Verificación Final ---
print("\n--- Verificación Final de Nulos ---")
nulos_final = abt.isna().sum().sum()
if nulos_final == 0:
    print("✅ ¡Éxito! La ABT está 100% libre de valores nulos.")
else:
    print(f"⚠️ ¡Atención! Todavía quedan {nulos_final} nulos en la ABT.")
```

    --- Paso 3.6: Imputaciones Simples y Robustez ---
    Buscando nulos restantes en 64 columnas...
    ¡Excelente! No quedan valores nulos en la ABT.
    
    --- Verificación Final de Nulos ---
    ✅ ¡Éxito! La ABT está 100% libre de valores nulos.
    


```python
# --- Paso 3.6: Winsorización de Outliers (al p99) ---
print("--- Paso 3.6: Aplicando Winsorización (al p99) ---")

# 1. Definimos las columnas a "winsorizar"
#    Estas son las variables de montos y ratios más sensibles a outliers.
cols_to_winsorize = ['claimed_amount', 'premium_annual', 'claim_to_premium_ratio']

for col in cols_to_winsorize:
    # 2. Calculamos el percentil 99 (p99)
    p99 = abt[col].quantile(0.99)

    # 3. Creamos la nueva columna winsorizada (con sufijo '_w')
    new_col_name = f"{col}_w"

    # 4. Usamos .clip() para recortar los valores
    #    Cualquier valor por encima de p99 se reemplazará por p99
    abt[new_col_name] = abt[col].clip(upper=p99)

    print(f"Columna '{col}':")
    print(f"  - Valor Máx. Original: {abt[col].max():,.2f}")
    print(f"  - Límite p99:          {p99:,.2f}")
    print(f"  - Valor Máx. Nuevo:    {abt[new_col_name].max():,.2f}")

# --- Verificación ---
print("\n--- Winsorización Completada ---")
print("Ejemplo de las nuevas columnas:")
print(abt[['claimed_amount', 'claimed_amount_w', 'claim_to_premium_ratio', 'claim_to_premium_ratio_w']].head())
```

    --- Paso 3.6: Aplicando Winsorización (al p99) ---
    Columna 'claimed_amount':
      - Valor Máx. Original: 3,537,219.78
      - Límite p99:          591,366.29
      - Valor Máx. Nuevo:    591,366.29
    Columna 'premium_annual':
      - Valor Máx. Original: 849,867.64
      - Límite p99:          567,208.58
      - Valor Máx. Nuevo:    567,208.58
    Columna 'claim_to_premium_ratio':
      - Valor Máx. Original: 29.73
      - Límite p99:          3.78
      - Valor Máx. Nuevo:    3.78
    
    --- Winsorización Completada ---
    Ejemplo de las nuevas columnas:
       claimed_amount  claimed_amount_w  claim_to_premium_ratio  \
    0       108931.44         108931.44                0.576078   
    1       166856.17         166856.17                0.479309   
    2       435860.16         435860.16                4.266978   
    3       143008.85         143008.85                0.506667   
    4       180723.19         180723.19                0.350378   
    
       claim_to_premium_ratio_w  
    0                  0.576078  
    1                  0.479309  
    2                  3.782292  
    3                  0.506667  
    4                  0.350378  
    


```python
# --- Paso 3.4: Features Históricas (Versión Final Robusta) ---
print("--- Paso 3.4: Features Históricas (Conteos y Tasas) ---")

# 1. PREPARACIÓN
print("Preparando dataframes para el merge...")
abt_main = abt[['claim_id', 't0', 'customer_id', 'customer_tenure_days']].copy()
claims_hist = claims[['claim_id', 'report_date', 'customer_id']].copy()
claims_hist = claims_hist.rename(columns={
    'claim_id': 'claim_id_hist',
    'report_date': 'report_date_hist'
})

# 2. EL "GOLDEN MERGE"
print("Realizando self-merge por customer_id...")
abt_merged = abt_main.merge(
    claims_hist,
    on='customer_id',
    how='left'
)

# 3. ¡EL FILTRO ANTI-LEAKAGE! 🔒
print("Aplicando filtro Anti-Leakage (report_date < t0)...")
hist_events = abt_merged[
    (abt_merged['report_date_hist'] < abt_merged['t0']) &
    (abt_merged['claim_id'] != abt_merged['claim_id_hist'])
].copy()

print(f"Se encontraron {len(hist_events)} eventos históricos válidos.")

# 4. CREAR VENTANAS DE TIEMPO
print("Creando ventanas de tiempo...")
hist_events['days_diff'] = (hist_events['t0'] - hist_events['report_date_hist']).dt.days

# 5. CALCULAR AGREGADOS
print("Calculando agregados históricos...")
agg_days_since = hist_events.groupby('claim_id').agg(
    days_since_last_claim=('days_diff', 'min')
)
agg_windows = pd.concat([
    hist_events[hist_events['days_diff'] <= 30].groupby('claim_id')['claim_id_hist'].nunique().rename('prev_claims_30d'),
    hist_events[hist_events['days_diff'] <= 90].groupby('claim_id')['claim_id_hist'].nunique().rename('prev_claims_90d'),
    hist_events[hist_events['days_diff'] <= 180].groupby('claim_id')['claim_id_hist'].nunique().rename('prev_claims_180d'),
    hist_events[hist_events['days_diff'] <= 365].groupby('claim_id')['claim_id_hist'].nunique().rename('prev_claims_365d')
], axis=1)

# 6. CONSOLIDAR Y PREPARAR PARA UNIR
all_aggs = pd.concat([agg_days_since, agg_windows], axis=1)

# --- Protección contra Ejecución Repetida ---
new_hist_cols = list(all_aggs.columns)
cols_to_drop = [col for col in new_hist_cols if col in abt.columns]
if cols_to_drop:
    print(f"Eliminando columnas existentes antes del merge: {cols_to_drop}")
    abt = abt.drop(columns=cols_to_drop)
# --- Fin Protección ---

# UNIR A LA ABT (La forma CORRECTA)
print("Uniendo todos los agregados a la ABT...")
abt = abt.merge(all_aggs, left_on='claim_id', right_index=True, how='left')

# 7. IMPUTAR NULOS
print("Imputando nulos para siniestros sin historial...")
count_cols = ['prev_claims_30d', 'prev_claims_90d', 'prev_claims_180d', 'prev_claims_365d']
# Usamos reindex + fillna para seguridad
abt[count_cols] = abt.reindex(columns=count_cols, fill_value=0)

abt['days_since_last_claim'] = abt['days_since_last_claim'].fillna(9999)

# 8. TASA DE RECLAMOS
print("Calculando 'prev_claims_rate'...")
if 'prev_claims_365d' not in abt.columns: abt['prev_claims_365d'] = 0
abt['prev_claims_rate'] = abt['prev_claims_365d'] / (abt['customer_tenure_days'] + 1)

# --- Verificación ---
print("\n--- ¡Features Históricas Creadas! ---")
cols_to_show = ['claim_id', 't0', 'customer_tenure_days', 'prev_claims_365d', 'days_since_last_claim', 'prev_claims_rate']
cols_to_show = [col for col in cols_to_show if col in abt.columns] # Check if cols exist
print(abt[cols_to_show].head())
```

    --- Paso 3.4: Features Históricas (Conteos y Tasas) ---
    Preparando dataframes para el merge...
    Realizando self-merge por customer_id...
    Aplicando filtro Anti-Leakage (report_date < t0)...
    Se encontraron 56930 eventos históricos válidos.
    Creando ventanas de tiempo...
    Calculando agregados históricos...
    Eliminando columnas existentes antes del merge: ['days_since_last_claim', 'prev_claims_30d', 'prev_claims_90d', 'prev_claims_180d', 'prev_claims_365d']
    Uniendo todos los agregados a la ABT...
    Imputando nulos para siniestros sin historial...
    Calculando 'prev_claims_rate'...
    
    --- ¡Features Históricas Creadas! ---
        claim_id         t0  customer_tenure_days  prev_claims_365d  \
    0  CL0000001 2025-02-28                   195               NaN   
    1  CL0000003 2025-05-20                   220               NaN   
    2  CL0000004 2025-02-28                    50               1.0   
    3  CL0000005 2025-05-28                    40               NaN   
    4  CL0000007 2025-05-26                   381               6.0   
    
       days_since_last_claim  prev_claims_rate  
    0                 9999.0               NaN  
    1                 9999.0               NaN  
    2                    3.0          0.019608  
    3                 9999.0               NaN  
    4                    3.0          0.015707  
    


```python
abt
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>claim_id</th>
      <th>policy_id</th>
      <th>customer_id</th>
      <th>accident_date</th>
      <th>report_date</th>
      <th>claim_type</th>
      <th>injury_type</th>
      <th>accident_region</th>
      <th>claimed_amount</th>
      <th>fraud_flag</th>
      <th>...</th>
      <th>reporting_lag_days</th>
      <th>coverage_type</th>
      <th>is_full_coverage_on_old_car</th>
      <th>claimed_amount_w</th>
      <th>premium_annual_w</th>
      <th>days_since_last_claim</th>
      <th>prev_claims_30d</th>
      <th>prev_claims_90d</th>
      <th>prev_claims_180d</th>
      <th>prev_claims_365d</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>CL0000001</td>
      <td>P0016761</td>
      <td>C0013683</td>
      <td>2025-02-28</td>
      <td>2025-02-28</td>
      <td>Other</td>
      <td>no_injury</td>
      <td>NOA</td>
      <td>108931.44</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>Terceros</td>
      <td>0</td>
      <td>108931.44</td>
      <td>189091.61</td>
      <td>9999.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>1</th>
      <td>CL0000003</td>
      <td>P0013448</td>
      <td>C0012155</td>
      <td>2025-04-30</td>
      <td>2025-05-20</td>
      <td>Theft</td>
      <td>no_injury</td>
      <td>NOA</td>
      <td>166856.17</td>
      <td>0</td>
      <td>...</td>
      <td>20</td>
      <td>TercerosPlus</td>
      <td>0</td>
      <td>166856.17</td>
      <td>348117.95</td>
      <td>9999.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>2</th>
      <td>CL0000004</td>
      <td>P0057708</td>
      <td>C0035040</td>
      <td>2025-02-20</td>
      <td>2025-02-28</td>
      <td>Theft</td>
      <td>no_injury</td>
      <td>Centro</td>
      <td>435860.16</td>
      <td>1</td>
      <td>...</td>
      <td>8</td>
      <td>TercerosPlus</td>
      <td>0</td>
      <td>435860.16</td>
      <td>102147.26</td>
      <td>3.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>CL0000005</td>
      <td>P0023388</td>
      <td>C0002437</td>
      <td>2025-05-17</td>
      <td>2025-05-28</td>
      <td>Theft</td>
      <td>no_injury</td>
      <td>Patagonia</td>
      <td>143008.85</td>
      <td>1</td>
      <td>...</td>
      <td>11</td>
      <td>TodoRiesgo</td>
      <td>0</td>
      <td>143008.85</td>
      <td>282254.15</td>
      <td>9999.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>4</th>
      <td>CL0000007</td>
      <td>P0039934</td>
      <td>C0016011</td>
      <td>2025-05-23</td>
      <td>2025-05-26</td>
      <td>Collision</td>
      <td>no_injury</td>
      <td>Cuyo</td>
      <td>180723.19</td>
      <td>0</td>
      <td>...</td>
      <td>3</td>
      <td>Terceros</td>
      <td>0</td>
      <td>180723.19</td>
      <td>515794.96</td>
      <td>3.0</td>
      <td>2.0</td>
      <td>4.0</td>
      <td>4.0</td>
      <td>6.0</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>48609</th>
      <td>CL0079991</td>
      <td>P0051066</td>
      <td>C0048749</td>
      <td>2024-07-09</td>
      <td>2024-10-11</td>
      <td>Glass</td>
      <td>no_injury</td>
      <td>AMBA</td>
      <td>31623.91</td>
      <td>0</td>
      <td>...</td>
      <td>94</td>
      <td>Terceros</td>
      <td>0</td>
      <td>31623.91</td>
      <td>567208.58</td>
      <td>57.0</td>
      <td>NaN</td>
      <td>1.0</td>
      <td>2.0</td>
      <td>2.0</td>
    </tr>
    <tr>
      <th>48610</th>
      <td>CL0079993</td>
      <td>P0027161</td>
      <td>C0045127</td>
      <td>2025-01-28</td>
      <td>2025-03-07</td>
      <td>Theft</td>
      <td>no_injury</td>
      <td>Centro</td>
      <td>140670.10</td>
      <td>0</td>
      <td>...</td>
      <td>38</td>
      <td>Terceros</td>
      <td>0</td>
      <td>140670.10</td>
      <td>404967.33</td>
      <td>9999.0</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>48611</th>
      <td>CL0079995</td>
      <td>P0016534</td>
      <td>C0042488</td>
      <td>2025-05-18</td>
      <td>2025-05-29</td>
      <td>Glass</td>
      <td>no_injury</td>
      <td>Cuyo</td>
      <td>69148.66</td>
      <td>0</td>
      <td>...</td>
      <td>11</td>
      <td>TodoRiesgo</td>
      <td>0</td>
      <td>69148.66</td>
      <td>259561.80</td>
      <td>12.0</td>
      <td>1.0</td>
      <td>2.0</td>
      <td>3.0</td>
      <td>3.0</td>
    </tr>
    <tr>
      <th>48612</th>
      <td>CL0079998</td>
      <td>P0029712</td>
      <td>C0043628</td>
      <td>2025-03-07</td>
      <td>2025-04-14</td>
      <td>Collision</td>
      <td>no_injury</td>
      <td>Centro</td>
      <td>69867.02</td>
      <td>0</td>
      <td>...</td>
      <td>38</td>
      <td>Terceros</td>
      <td>0</td>
      <td>69867.02</td>
      <td>126889.64</td>
      <td>16.0</td>
      <td>1.0</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>2.0</td>
    </tr>
    <tr>
      <th>48613</th>
      <td>CL0080000</td>
      <td>P0055393</td>
      <td>C0002790</td>
      <td>2025-01-31</td>
      <td>2025-02-16</td>
      <td>Theft</td>
      <td>no_injury</td>
      <td>Patagonia</td>
      <td>57245.55</td>
      <td>0</td>
      <td>...</td>
      <td>16</td>
      <td>Terceros</td>
      <td>0</td>
      <td>57245.55</td>
      <td>151730.31</td>
      <td>18.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
<p>48614 rows × 66 columns</p>
</div>




```python
abt.isnull().sum()

```




    claim_id                     0
    policy_id                    0
    customer_id                  0
    accident_date                0
    report_date                  0
                             ...  
    days_since_last_claim        0
    prev_claims_30d          32225
    prev_claims_90d          24823
    prev_claims_180d         21920
    prev_claims_365d         21253
    Length: 66, dtype: int64




```python
# --- Paso 3.4: Features Históricas (Versión Final CORREGIDA) ---
print("--- Paso 3.4: Features Históricas (Conteos y Tasas) ---")

# 1. PREPARACIÓN
print("Preparando dataframes para el merge...")
abt_main = abt[['claim_id', 't0', 'customer_id', 'customer_tenure_days']].copy()
claims_hist = claims[['claim_id', 'report_date', 'customer_id']].copy()
claims_hist = claims_hist.rename(columns={
    'claim_id': 'claim_id_hist',
    'report_date': 'report_date_hist'
})

# 2. EL "GOLDEN MERGE"
print("Realizando self-merge por customer_id...")
abt_merged = abt_main.merge(
    claims_hist,
    on='customer_id',
    how='left'
)

# 3. ¡EL FILTRO ANTI-LEAKAGE! 🔒
print("Aplicando filtro Anti-Leakage (report_date < t0)...")
hist_events = abt_merged[
    (abt_merged['report_date_hist'] < abt_merged['t0']) &
    (abt_merged['claim_id'] != abt_merged['claim_id_hist'])
].copy()

print(f"Se encontraron {len(hist_events)} eventos históricos válidos.")

# 4. CREAR VENTANAS DE TIEMPO
print("Creando ventanas de tiempo...")
hist_events['days_diff'] = (hist_events['t0'] - hist_events['report_date_hist']).dt.days

# 5. CALCULAR AGREGADOS
print("Calculando agregados históricos...")
agg_days_since = hist_events.groupby('claim_id').agg(
    days_since_last_claim=('days_diff', 'min')
)
agg_windows = pd.concat([
    hist_events[hist_events['days_diff'] <= 30].groupby('claim_id')['claim_id_hist'].nunique().rename('prev_claims_30d'),
    hist_events[hist_events['days_diff'] <= 90].groupby('claim_id')['claim_id_hist'].nunique().rename('prev_claims_90d'),
    hist_events[hist_events['days_diff'] <= 180].groupby('claim_id')['claim_id_hist'].nunique().rename('prev_claims_180d'),
    hist_events[hist_events['days_diff'] <= 365].groupby('claim_id')['claim_id_hist'].nunique().rename('prev_claims_365d')
], axis=1)

# 6. CONSOLIDAR Y PREPARAR PARA UNIR
all_aggs = pd.concat([agg_days_since, agg_windows], axis=1)

# --- Protección contra Ejecución Repetida ---
new_hist_cols = list(all_aggs.columns)
cols_to_drop = [col for col in new_hist_cols if col in abt.columns]
if cols_to_drop:
    print(f"Eliminando columnas existentes antes del merge: {cols_to_drop}")
    abt = abt.drop(columns=cols_to_drop)
# --- Fin Protección ---

# UNIR A LA ABT (La forma CORRECTA)
print("Uniendo todos los agregados a la ABT...")
abt = abt.merge(all_aggs, left_on='claim_id', right_index=True, how='left')

# 7. IMPUTAR NULOS
print("Imputando nulos para siniestros sin historial...")
count_cols = ['prev_claims_30d', 'prev_claims_90d', 'prev_claims_180d', 'prev_claims_365d']

# --- ESTA ES LA LÍNEA CORREGIDA ---
# Usamos .fillna(0) para rellenar los nulos en las columnas de conteo
abt[count_cols] = abt[count_cols].fillna(0)

abt['days_since_last_claim'] = abt['days_since_last_claim'].fillna(9999)

# 8. TASA DE RECLAMOS
print("Calculando 'prev_claims_rate'...")
abt['prev_claims_rate'] = abt['prev_claims_365d'] / (abt['customer_tenure_days'] + 1)

# --- Verificación ---
print("\n--- ¡Features Históricas Creadas! ---")
cols_to_show = ['claim_id', 't0', 'customer_tenure_days', 'prev_claims_365d', 'days_since_last_claim', 'prev_claims_rate']
cols_to_show = [col for col in cols_to_show if col in abt.columns] # Check if cols exist
print(abt[cols_to_show].head())
```

    --- Paso 3.4: Features Históricas (Conteos y Tasas) ---
    Preparando dataframes para el merge...
    Realizando self-merge por customer_id...
    Aplicando filtro Anti-Leakage (report_date < t0)...
    Se encontraron 56930 eventos históricos válidos.
    Creando ventanas de tiempo...
    Calculando agregados históricos...
    Eliminando columnas existentes antes del merge: ['days_since_last_claim', 'prev_claims_30d', 'prev_claims_90d', 'prev_claims_180d', 'prev_claims_365d']
    Uniendo todos los agregados a la ABT...
    Imputando nulos para siniestros sin historial...
    Calculando 'prev_claims_rate'...
    
    --- ¡Features Históricas Creadas! ---
        claim_id         t0  customer_tenure_days  prev_claims_365d  \
    0  CL0000001 2025-02-28                   195               0.0   
    1  CL0000003 2025-05-20                   220               0.0   
    2  CL0000004 2025-02-28                    50               1.0   
    3  CL0000005 2025-05-28                    40               0.0   
    4  CL0000007 2025-05-26                   381               6.0   
    
       days_since_last_claim  prev_claims_rate  
    0                 9999.0          0.000000  
    1                 9999.0          0.000000  
    2                    3.0          0.019608  
    3                 9999.0          0.000000  
    4                    3.0          0.015707  
    


```python
print("--- Iniciando el Validador de Leakage (Paso 4) ---")

# Asumimos que 'abt', 'claims', 'payments', 'unsuccessful_claims',
# y 'fraud_identification' están cargados en memoria.

# ======================================================================
# ## Check 1: Columnas Prohibidas
#    Revisamos que ninguna columna de evento POST-T0 se haya colado
#    en la ABT (ej. 'decision_date', 'payment_type', 'status', etc.)
# ======================================================================
print("\n--- Check 1: Columnas Prohibidas ---")

# Lista de columnas que, si estuvieran, indicarían un leakage directo
# (Excluimos 'claim_id' y 'customer_id' que son llaves)
forbidden_cols = [
    # De unsuccessful_claims
    'unsuccessful_id', 'decision_date', 'reason',
    # De payments
    'payment_id', 'payment_date', 'payment_type', 'recovery_reason',
    # De fraud_identification
    'fraud_event_id', 'check_date', 'status'
]

# Buscamos la intersección entre las columnas de nuestra ABT y las prohibidas
leaky_cols_found = set(abt.columns) & set(forbidden_cols)

if len(leaky_cols_found) == 0:
    print("✅ PASÓ: No se encontraron columnas prohibidas (post-t0) en la ABT.")
else:
    print(f"❌ FALLÓ: Se encontraron columnas con leakage directo: {leaky_cols_found}")

# ======================================================================
# ## Check 3: Splits Consistentes
#    Verificamos que nuestra ABT respeta la ventana temporal que definimos
#    (es decir, que no hay reclamos posteriores al 2025-05-31)
# ======================================================================
print("\n--- Check 3: Splits Consistentes (Ventana Temporal) ---")

fecha_corte = pd.to_datetime("2025-05-31")
max_date_in_abt = abt['t0'].max()

if max_date_in_abt <= fecha_corte:
    print(f"✅ PASÓ: La fecha máxima en la ABT es {max_date_in_abt.date()}, respetando el corte de {fecha_corte.date()}.")
else:
    print(f"❌ FALLÓ: La ABT contiene datos hasta {max_date_in_abt.date()}, lo cual supera el corte de {fecha_corte.date()}.")

# ======================================================================
# ## Checks 2 & 4: Censura Temporal y Exclusión del Siniestro Actual
#    Esta es la prueba más importante.
#    Tomamos un cliente "problemático" (con muchos siniestros) y
#    recalculamos manualmente sus features históricas (prev_claims_365d)
#    para asegurarnos de que (A) solo se usa data < t0 y (B) el siniestro
#    actual no se cuenta a sí mismo.
# ======================================================================
print("\n--- Checks 2 & 4: Censura Temporal (< t0) y Auto-exclusión ---")

validation_passed = True
try:
    # 1. Buscamos al cliente con más siniestros en nuestra ABT
    customer_id_test = abt['customer_id'].value_counts().idxmax()

    # 2. Obtenemos todos sus siniestros de la ABT (ordenados por fecha)
    customer_claims_abt = abt[abt['customer_id'] == customer_id_test].sort_values(by='t0')

    # 3. Obtenemos su historial crudo de la tabla 'claims'
    customer_claims_hist = claims[claims['customer_id'] == customer_id_test].copy()

    print(f"Validando contra el cliente {customer_id_test} (tiene {len(customer_claims_abt)} siniestros)")

    # 4. Iteramos por cada siniestro y recalculamos
    for index, abt_row in customer_claims_abt.iterrows():
        claim_id_actual = abt_row['claim_id']
        t0_actual = abt_row['t0']

        # Valor en nuestra ABT
        abt_value_count = abt_row['prev_claims_365d']

        # Recálculo Manual
        ventana_inicio = t0_actual - pd.Timedelta(days=365)

        manual_hist_events = customer_claims_hist[
            (customer_claims_hist['report_date'] < t0_actual) & # Check 2: Censura Temporal
            (customer_claims_hist['report_date'] >= ventana_inicio)
            # Check 4 (implícito): al usar < t0_actual, el siniestro actual queda fuera
        ]

        manual_value_count = len(manual_hist_events)

        # 5. Assert (Comprobar)
        assert abt_value_count == manual_value_count, f"Error en {claim_id_actual}: ABT dice {abt_value_count} pero el cálculo manual es {manual_value_count}"

    print("✅ PASÓ: Todos los conteos históricos recalculados coinciden con la ABT.")

except AssertionError as e:
    print(f"❌ FALLÓ: {e}")
    validation_passed = False
except Exception as e:
    print(f"❌ FALLÓ: Ocurrió un error inesperado durante la validación: {e}")
    validation_passed = False

# ======================================================================
# ## Salida: 10 Ejemplos de Filas Problemáticas (Validación Visual)
#    Mostramos el resultado para el cliente "problemático", demostrando
#    cómo las variables históricas se calculan correctamente "as-of t0".
# ======================================================================
if validation_passed:
    print("\n--- Salida: Ejemplos de Filas Problemáticas (Validación Visual) ---")

    # Seleccionamos las columnas clave del historial que creamos
    cols_to_show = [
        'claim_id',
        't0',
        'prev_claims_30d',
        'prev_claims_365d',
        'days_since_last_claim',
        'prev_claims_sum',
        'prev_payments_sum'
    ]

    # Usamos el mismo cliente de la prueba anterior
    customer_claims_abt_example = abt[abt['customer_id'] == customer_id_test][cols_to_show].sort_values(by='t0')

    print(f"Mostrando historial para el cliente {customer_id_test}. Observa cómo los conteos (ej. 'prev_claims_365d') aumentan\n"
          f"y 'days_since_last_claim' se reinicia, demostrando el cálculo 'as-of t0'.\n")

    # Mostramos hasta 10 ejemplos
    print(customer_claims_abt_example.head(10).to_string())
else:
    print("\nNo se pueden mostrar ejemplos porque la validación (Checks 2 & 4) falló.")
```

    --- Iniciando el Validador de Leakage (Paso 4) ---
    
    --- Check 1: Columnas Prohibidas ---
    ✅ PASÓ: No se encontraron columnas prohibidas (post-t0) en la ABT.
    
    --- Check 3: Splits Consistentes (Ventana Temporal) ---
    ✅ PASÓ: La fecha máxima en la ABT es 2025-05-31, respetando el corte de 2025-05-31.
    
    --- Checks 2 & 4: Censura Temporal (< t0) y Auto-exclusión ---
    Validando contra el cliente C0015650 (tiene 15 siniestros)
    ✅ PASÓ: Todos los conteos históricos recalculados coinciden con la ABT.
    
    --- Salida: Ejemplos de Filas Problemáticas (Validación Visual) ---
    Mostrando historial para el cliente C0015650. Observa cómo los conteos (ej. 'prev_claims_365d') aumentan
    y 'days_since_last_claim' se reinicia, demostrando el cálculo 'as-of t0'.
    
            claim_id         t0  prev_claims_30d  prev_claims_365d  days_since_last_claim  prev_claims_sum  prev_payments_sum
    97     CL0000171 2024-04-14              0.0               0.0                 9999.0             0.00               0.00
    25560  CL0042204 2024-07-02              0.0               1.0                   79.0         27939.20               0.00
    8380   CL0013830 2024-08-08              0.0               2.0                   37.0        178328.09          179893.26
    32000  CL0052636 2024-09-12              0.0               3.0                   35.0        207493.11          281158.70
    2829   CL0004666 2024-10-11              1.0               4.0                   29.0        262837.11          281158.70
    1492   CL0002490 2024-10-12              2.0               5.0                    1.0        339450.61          281158.70
    14722  CL0024250 2024-10-23              2.0               6.0                   11.0        433654.01          329678.28
    22888  CL0037838 2024-11-17              1.0               7.0                   25.0        504368.39          376081.69
    32043  CL0052713 2024-11-21              2.0               8.0                    4.0        852038.76          376081.69
    7351   CL0012148 2024-11-26              2.0               9.0                    5.0        979569.34          510547.87
    

a| Área                   | Descripción                                                                     |
| ---------------------- | ------------------------------------------------------------------------------- |
| **Rasgos del reclamo** | Tipo, región, monto, ratio vs prima, soft tissue                                |
| **Cliente**            | Género, ubicación, income, antigüedad                                           |
| **Póliza**             | Prima, tipo de cobertura, canal, edad del vehículo                              |
| **Histórico**          | Reclamos previos (por ventana y tipo), días desde último, montos, pagos previos |
| **Contexto**           | Densidad regional mensual, mes del año                                          |
| **Variable propia**    | `is_out_of_region`: ¿declara fuera de su región habitual?                       |
| **Robustez**           | Imputaciones simples + winsorización                                            |


# Paso 4— Validador de **leakage**

**Objetivo:** demostrar con reglas que **no hay fuga de información**.

**El validador debe chequear al menos:**  
1. **Columnas prohibidas** en el set de features:  cualquier columna proveniente de `unsuccessful_claims`, `payments`, `fraud_identification` del **mismo `claim_id`**.  
2. **Censura temporal**: los agregados “as‑of” deben usar solo eventos con fecha **< t0**. Una prueba útil es recalcular una métrica con la frontera en `t0` y en `t0‑1 día`: al retroceder la frontera, el valor **no puede aumentar**.  
3. **Splits consistentes**: cada fila está en su ventana correcta y no hay violaciones obvias de orden temporal por `customer_id` (documentá el criterio si usás agrupamiento).

4. Los conteos previos excluyen el siniestro actual.


**Salida esperada:** un resumen PASÓ/FALLÓ por regla y, mostrar hasta 10 ejemplos de filas que podrìan haber sido problemáticas, demostrar que en esos casos se calcularon bien las variabels sin tomar información del futuro.




```python
import pandas as pd
import numpy as np

print("--- Iniciando el Validador de Leakage (Paso 4) ---")

# Asumimos que 'abt', 'claims', 'payments', 'unsuccessful_claims',
# y 'fraud_identification' están cargados en memoria.

# ======================================================================
# ## Check 1: Columnas Prohibidas
#    Revisamos que ninguna columna de evento POST-T0 se haya colado
#    en la ABT (ej. 'decision_date', 'payment_type', 'status', etc.)
# ======================================================================
print("\n--- Check 1: Columnas Prohibidas ---")

# Lista de columnas que, si estuvieran, indicarían un leakage directo
# (Excluimos 'claim_id' y 'customer_id' que son llaves)
forbidden_cols = [
    # De unsuccessful_claims
    'unsuccessful_id', 'decision_date', 'reason',
    # De payments
    'payment_id', 'payment_date', 'payment_type', 'recovery_reason',
    # De fraud_identification
    'fraud_event_id', 'check_date', 'status'
]

# Buscamos la intersección entre las columnas de nuestra ABT y las prohibidas
leaky_cols_found = set(abt.columns) & set(forbidden_cols)

if len(leaky_cols_found) == 0:
    print("✅ PASÓ: No se encontraron columnas prohibidas (post-t0) en la ABT.")
else:
    print(f"❌ FALLÓ: Se encontraron columnas con leakage directo: {leaky_cols_found}")

# ======================================================================
# ## Check 3: Splits Consistentes
#    Verificamos que nuestra ABT respeta la ventana temporal que definimos
#    (es decir, que no hay reclamos posteriores al 2025-05-31)
# ======================================================================
print("\n--- Check 3: Splits Consistentes (Ventana Temporal) ---")

fecha_corte = pd.to_datetime("2025-05-31")
max_date_in_abt = abt['t0'].max()

if max_date_in_abt <= fecha_corte:
    print(f"✅ PASÓ: La fecha máxima en la ABT es {max_date_in_abt.date()}, respetando el corte de {fecha_corte.date()}.")
else:
    print(f"❌ FALLÓ: La ABT contiene datos hasta {max_date_in_abt.date()}, lo cual supera el corte de {fecha_corte.date()}.")

# ======================================================================
# ## Checks 2 & 4: Censura Temporal y Exclusión del Siniestro Actual
#    Esta es la prueba más importante.
#    Tomamos un cliente "problemático" (con muchos siniestros) y
#    recalculamos manualmente sus features históricas (prev_claims_365d)
#    para asegurarnos de que (A) solo se usa data < t0 y (B) el siniestro
#    actual no se cuenta a sí mismo.
# ======================================================================
print("\n--- Checks 2 & 4: Censura Temporal (< t0) y Auto-exclusión ---")

validation_passed = True
try:
    # 1. Buscamos al cliente con más siniestros en nuestra ABT
    customer_id_test = abt['customer_id'].value_counts().idxmax()

    # 2. Obtenemos todos sus siniestros de la ABT (ordenados por fecha)
    customer_claims_abt = abt[abt['customer_id'] == customer_id_test].sort_values(by='t0')

    # 3. Obtenemos su historial crudo de la tabla 'claims'
    customer_claims_hist = claims[claims['customer_id'] == customer_id_test].copy()

    print(f"Validando contra el cliente {customer_id_test} (tiene {len(customer_claims_abt)} siniestros)")

    # 4. Iteramos por cada siniestro y recalculamos
    for index, abt_row in customer_claims_abt.iterrows():
        claim_id_actual = abt_row['claim_id']
        t0_actual = abt_row['t0']

        # Valor en nuestra ABT
        abt_value_count = abt_row['prev_claims_365d']

        # Recálculo Manual
        ventana_inicio = t0_actual - pd.Timedelta(days=365)

        manual_hist_events = customer_claims_hist[
            (customer_claims_hist['report_date'] < t0_actual) & # Check 2: Censura Temporal
            (customer_claims_hist['report_date'] >= ventana_inicio)
            # Check 4 (implícito): al usar < t0_actual, el siniestro actual queda fuera
        ]

        manual_value_count = len(manual_hist_events)

        # 5. Assert (Comprobar)
        assert abt_value_count == manual_value_count, f"Error en {claim_id_actual}: ABT dice {abt_value_count} pero el cálculo manual es {manual_value_count}"

    print("✅ PASÓ: Todos los conteos históricos recalculados coinciden con la ABT.")

except AssertionError as e:
    print(f"❌ FALLÓ: {e}")
    validation_passed = False
except Exception as e:
    print(f"❌ FALLÓ: Ocurrió un error inesperado durante la validación: {e}")
    validation_passed = False

# ======================================================================
# ## Salida: 10 Ejemplos de Filas Problemáticas (Validación Visual)
#    Mostramos el resultado para el cliente "problemático", demostrando
#    cómo las variables históricas se calculan correctamente "as-of t0".
# ======================================================================
if validation_passed:
    print("\n--- Salida: Ejemplos de Filas Problemáticas (Validación Visual) ---")

    # Seleccionamos las columnas clave del historial que creamos
    cols_to_show = [
        'claim_id',
        't0',
        'prev_claims_30d',
        'prev_claims_365d',
        'days_since_last_claim',
        'prev_claims_sum',
        'prev_payments_sum'
    ]

    # Usamos el mismo cliente de la prueba anterior
    customer_claims_abt_example = abt[abt['customer_id'] == customer_id_test][cols_to_show].sort_values(by='t0')

    print(f"Mostrando historial para el cliente {customer_id_test}. Observa cómo los conteos (ej. 'prev_claims_365d') aumentan\n"
          f"y 'days_since_last_claim' se reinicia, demostrando el cálculo 'as-of t0'.\n")

    # Mostramos hasta 10 ejemplos
    print(customer_claims_abt_example.head(20).to_string())
else:
    print("\nNo se pueden mostrar ejemplos porque la validación (Checks 2 & 4) falló.")
```

    --- Iniciando el Validador de Leakage (Paso 4) ---
    
    --- Check 1: Columnas Prohibidas ---
    ✅ PASÓ: No se encontraron columnas prohibidas (post-t0) en la ABT.
    
    --- Check 3: Splits Consistentes (Ventana Temporal) ---
    ✅ PASÓ: La fecha máxima en la ABT es 2025-05-31, respetando el corte de 2025-05-31.
    
    --- Checks 2 & 4: Censura Temporal (< t0) y Auto-exclusión ---
    Validando contra el cliente C0015650 (tiene 15 siniestros)
    ✅ PASÓ: Todos los conteos históricos recalculados coinciden con la ABT.
    
    --- Salida: Ejemplos de Filas Problemáticas (Validación Visual) ---
    Mostrando historial para el cliente C0015650. Observa cómo los conteos (ej. 'prev_claims_365d') aumentan
    y 'days_since_last_claim' se reinicia, demostrando el cálculo 'as-of t0'.
    
            claim_id         t0  prev_claims_30d  prev_claims_365d  days_since_last_claim  prev_claims_sum  prev_payments_sum
    97     CL0000171 2024-04-14              0.0               0.0                 9999.0             0.00               0.00
    25560  CL0042204 2024-07-02              0.0               1.0                   79.0         27939.20               0.00
    8380   CL0013830 2024-08-08              0.0               2.0                   37.0        178328.09          179893.26
    32000  CL0052636 2024-09-12              0.0               3.0                   35.0        207493.11          281158.70
    2829   CL0004666 2024-10-11              1.0               4.0                   29.0        262837.11          281158.70
    1492   CL0002490 2024-10-12              2.0               5.0                    1.0        339450.61          281158.70
    14722  CL0024250 2024-10-23              2.0               6.0                   11.0        433654.01          329678.28
    22888  CL0037838 2024-11-17              1.0               7.0                   25.0        504368.39          376081.69
    32043  CL0052713 2024-11-21              2.0               8.0                    4.0        852038.76          376081.69
    7351   CL0012148 2024-11-26              2.0               9.0                    5.0        979569.34          510547.87
    16765  CL0027685 2024-12-10              3.0              10.0                   14.0       1013393.47          655960.80
    39152  CL0064445 2024-12-12              4.0              11.0                    2.0       1130992.03          655960.80
    13277  CL0021915 2025-03-11              0.0              12.0                   89.0       1226312.62         1139470.48
    8922   CL0014771 2025-05-31              0.0              12.0                   81.0       1714103.07         2495575.87
    22650  CL0037421 2025-05-31              0.0              12.0                   81.0       1714103.07         2495575.87
    


```python
 abt
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>claim_id</th>
      <th>policy_id</th>
      <th>customer_id</th>
      <th>accident_date</th>
      <th>report_date</th>
      <th>claim_type</th>
      <th>injury_type</th>
      <th>accident_region</th>
      <th>claimed_amount</th>
      <th>fraud_flag</th>
      <th>...</th>
      <th>reporting_lag_days</th>
      <th>coverage_type</th>
      <th>is_full_coverage_on_old_car</th>
      <th>claimed_amount_w</th>
      <th>premium_annual_w</th>
      <th>days_since_last_claim</th>
      <th>prev_claims_30d</th>
      <th>prev_claims_90d</th>
      <th>prev_claims_180d</th>
      <th>prev_claims_365d</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>CL0000001</td>
      <td>P0016761</td>
      <td>C0013683</td>
      <td>2025-02-28</td>
      <td>2025-02-28</td>
      <td>Other</td>
      <td>no_injury</td>
      <td>NOA</td>
      <td>108931.44</td>
      <td>0</td>
      <td>...</td>
      <td>0</td>
      <td>Terceros</td>
      <td>0</td>
      <td>108931.44</td>
      <td>189091.61</td>
      <td>9999.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>CL0000003</td>
      <td>P0013448</td>
      <td>C0012155</td>
      <td>2025-04-30</td>
      <td>2025-05-20</td>
      <td>Theft</td>
      <td>no_injury</td>
      <td>NOA</td>
      <td>166856.17</td>
      <td>0</td>
      <td>...</td>
      <td>20</td>
      <td>TercerosPlus</td>
      <td>0</td>
      <td>166856.17</td>
      <td>348117.95</td>
      <td>9999.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>CL0000004</td>
      <td>P0057708</td>
      <td>C0035040</td>
      <td>2025-02-20</td>
      <td>2025-02-28</td>
      <td>Theft</td>
      <td>no_injury</td>
      <td>Centro</td>
      <td>435860.16</td>
      <td>1</td>
      <td>...</td>
      <td>8</td>
      <td>TercerosPlus</td>
      <td>0</td>
      <td>435860.16</td>
      <td>102147.26</td>
      <td>3.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>CL0000005</td>
      <td>P0023388</td>
      <td>C0002437</td>
      <td>2025-05-17</td>
      <td>2025-05-28</td>
      <td>Theft</td>
      <td>no_injury</td>
      <td>Patagonia</td>
      <td>143008.85</td>
      <td>1</td>
      <td>...</td>
      <td>11</td>
      <td>TodoRiesgo</td>
      <td>0</td>
      <td>143008.85</td>
      <td>282254.15</td>
      <td>9999.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>CL0000007</td>
      <td>P0039934</td>
      <td>C0016011</td>
      <td>2025-05-23</td>
      <td>2025-05-26</td>
      <td>Collision</td>
      <td>no_injury</td>
      <td>Cuyo</td>
      <td>180723.19</td>
      <td>0</td>
      <td>...</td>
      <td>3</td>
      <td>Terceros</td>
      <td>0</td>
      <td>180723.19</td>
      <td>515794.96</td>
      <td>3.0</td>
      <td>2.0</td>
      <td>4.0</td>
      <td>4.0</td>
      <td>6.0</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>48609</th>
      <td>CL0079991</td>
      <td>P0051066</td>
      <td>C0048749</td>
      <td>2024-07-09</td>
      <td>2024-10-11</td>
      <td>Glass</td>
      <td>no_injury</td>
      <td>AMBA</td>
      <td>31623.91</td>
      <td>0</td>
      <td>...</td>
      <td>94</td>
      <td>Terceros</td>
      <td>0</td>
      <td>31623.91</td>
      <td>567208.58</td>
      <td>57.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>2.0</td>
      <td>2.0</td>
    </tr>
    <tr>
      <th>48610</th>
      <td>CL0079993</td>
      <td>P0027161</td>
      <td>C0045127</td>
      <td>2025-01-28</td>
      <td>2025-03-07</td>
      <td>Theft</td>
      <td>no_injury</td>
      <td>Centro</td>
      <td>140670.10</td>
      <td>0</td>
      <td>...</td>
      <td>38</td>
      <td>Terceros</td>
      <td>0</td>
      <td>140670.10</td>
      <td>404967.33</td>
      <td>9999.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>48611</th>
      <td>CL0079995</td>
      <td>P0016534</td>
      <td>C0042488</td>
      <td>2025-05-18</td>
      <td>2025-05-29</td>
      <td>Glass</td>
      <td>no_injury</td>
      <td>Cuyo</td>
      <td>69148.66</td>
      <td>0</td>
      <td>...</td>
      <td>11</td>
      <td>TodoRiesgo</td>
      <td>0</td>
      <td>69148.66</td>
      <td>259561.80</td>
      <td>12.0</td>
      <td>1.0</td>
      <td>2.0</td>
      <td>3.0</td>
      <td>3.0</td>
    </tr>
    <tr>
      <th>48612</th>
      <td>CL0079998</td>
      <td>P0029712</td>
      <td>C0043628</td>
      <td>2025-03-07</td>
      <td>2025-04-14</td>
      <td>Collision</td>
      <td>no_injury</td>
      <td>Centro</td>
      <td>69867.02</td>
      <td>0</td>
      <td>...</td>
      <td>38</td>
      <td>Terceros</td>
      <td>0</td>
      <td>69867.02</td>
      <td>126889.64</td>
      <td>16.0</td>
      <td>1.0</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>2.0</td>
    </tr>
    <tr>
      <th>48613</th>
      <td>CL0080000</td>
      <td>P0055393</td>
      <td>C0002790</td>
      <td>2025-01-31</td>
      <td>2025-02-16</td>
      <td>Theft</td>
      <td>no_injury</td>
      <td>Patagonia</td>
      <td>57245.55</td>
      <td>0</td>
      <td>...</td>
      <td>16</td>
      <td>Terceros</td>
      <td>0</td>
      <td>57245.55</td>
      <td>151730.31</td>
      <td>18.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
<p>48614 rows × 66 columns</p>
</div>



# paso 5



# Paso 5—  Otras Validaciones de calidad de la ABT

* **Grano**: 1 fila ↔ 1 `claim_id`. Sin duplicados.
* **Integridad**: sin huérfanas en joins, y todas las fechas dentro de la ventana.

* **Distribuciones**: revisar histogramas/percentiles de `claimed_amount`, `claim_to_premium_ratio`, conteos previos.

* **Analiza la relación** de las variables con el target y evalua las variables que potencialmente sean buenas para explicar el fraude.



```python
print("--- Paso 5: Validación de Grano ---")

# 1. Chequeo de duplicados
is_pk_unique = abt['claim_id'].is_unique
if is_pk_unique:
    print(f"✅ PASÓ: El grano es correcto. Hay {len(abt)} filas únicas.")
else:
    duplicados = abt['claim_id'].duplicated().sum()
    print(f"❌ FALLÓ: Se encontraron {duplicados} 'claim_id' duplicados.")

# 2. Chequeo de nulos en la PK
pk_nulls = abt['claim_id'].isna().sum()
if pk_nulls == 0:
    print("✅ PASÓ: No hay valores nulos en la llave primaria 'claim_id'.")
else:
    print(f"❌ FALLÓ: Se encontraron {pk_nulls} nulos en 'claim_id'.")
```

    --- Paso 5: Validación de Grano ---
    ✅ PASÓ: El grano es correcto. Hay 48614 filas únicas.
    ✅ PASÓ: No hay valores nulos en la llave primaria 'claim_id'.
    


```python
print("\n--- Paso 5: Validación de Integridad (Joins y Ventana) ---")

# 1. Chequeo de huérfanas (nulos post-join)
#    Revisamos columnas clave que vinieron de 'policies' y 'customers'
cols_from_joins = ['premium_annual', 'first_policy_date', 'gender']
join_nulls = abt[cols_from_joins].isna().sum()

if join_nulls.sum() == 0:
    print("✅ PASÓ: No se encontraron valores nulos en columnas clave de los joins.")
else:
    print("❌ FALLÓ: Se encontraron nulos post-join (huérfanas):")
    print(join_nulls[join_nulls > 0])

# 2. Chequeo de ventana temporal
max_date_in_abt = abt['t0'].max()
fecha_corte = pd.to_datetime("2025-05-31")

if max_date_in_abt <= fecha_corte:
    print(f"✅ PASÓ: Todas las fechas están dentro de la ventana (fecha máx: {max_date_in_abt.date()}).")
else:
    print(f"❌ FALLÓ: Se encontraron fechas fuera de la ventana (posteriores a {fecha_corte.date()}).")
```

    
    --- Paso 5: Validación de Integridad (Joins y Ventana) ---
    ✅ PASÓ: No se encontraron valores nulos en columnas clave de los joins.
    ✅ PASÓ: Todas las fechas están dentro de la ventana (fecha máx: 2025-05-31).
    


```python
import matplotlib.pyplot as plt
import seaborn as sns

print("\n--- Paso 5: Revisión de Distribuciones ---")

# 1. Percentiles (Usando .describe())
cols_to_describe = [
    'claimed_amount_w',
    'claim_to_premium_ratio_w',
    'prev_claims_365d',
    'days_since_last_claim',
    'reporting_lag_days' # La variable propia que creamos
]
print("Percentiles de variables clave:")
print(abt[cols_to_describe].describe(percentiles=[.25, .5, .75, .95, .99]).to_string())

# 2. Histogramas
print("\nGenerando histogramas...")
plt.figure(figsize=(18, 5))

# Histograma 1: Monto Reclamado (Winsorizado)
plt.subplot(1, 3, 1)
sns.histplot(abt['claimed_amount_w'], bins=50, kde=False)
plt.title('Distribución: Monto Reclamado (Winsorizado)')
plt.xlabel('Monto (ARS)')

# Histograma 2: Ratio Reclamo/Prima (Winsorizado)
plt.subplot(1, 3, 2)
sns.histplot(abt['claim_to_premium_ratio_w'], bins=50, kde=False)
plt.title('Distribución: Ratio Reclamo/Prima (Winsorizado)')
plt.xlabel('Ratio')

# Histograma 3: Conteos Previos (365d)
plt.subplot(1, 3, 3)
# Filtramos para ver mejor, excluyendo el 0 (sin historial)
sns.histplot(abt[abt['prev_claims_365d'] > 0]['prev_claims_365d'], bins=abt['prev_claims_365d'].max().astype(int))
plt.title('Distribución: Conteos Previos 365d (excl. 0)')
plt.xlabel('N° de Reclamos Previos')

plt.tight_layout()
plt.show()
```

    
    --- Paso 5: Revisión de Distribuciones ---
    Percentiles de variables clave:
           claimed_amount_w  claim_to_premium_ratio_w  prev_claims_365d  days_since_last_claim  reporting_lag_days
    count      48614.000000              48614.000000      48614.000000           48614.000000        48614.000000
    mean      122999.860515                  0.687041          1.168264            4390.770580           20.168923
    std       100909.556934                  0.657288          1.475223            4940.064916           34.675539
    min         5000.000000                  0.013693          0.000000               1.000000            0.000000
    25%        55292.995000                  0.255238          0.000000              15.000000            1.000000
    50%        95770.380000                  0.481024          1.000000              99.000000            6.000000
    75%       156670.655000                  0.878945          2.000000            9999.000000           22.000000
    95%       319730.228500                  1.991576          4.000000            9999.000000           95.000000
    99%       591288.795173                  3.782131          6.000000            9999.000000          168.870000
    max       591366.287900                  3.782292         14.000000            9999.000000          310.000000
    
    Generando histogramas...
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_66_1.png)
    



```python
print("\n--- Paso 5: Análisis de Relación con el Target (Numérico) ---")
print("Comparando la media de variables clave entre Fraude (1) y No Fraude (0):")

# Agrupamos por el target y calculamos la media
key_vars_analysis = abt.groupby('target')[cols_to_describe].mean()
print(key_vars_analysis.to_string())

print("\n--- Hallazgos Preliminares ---")
print("Buscamos diferencias grandes entre la fila 0 y 1:")
for col in cols_to_describe:
    mean_diff_pct = (key_vars_analysis.loc[1, col] - key_vars_analysis.loc[0, col]) / key_vars_analysis.loc[0, col]
    if abs(mean_diff_pct) > 0.1: # Si hay más de un 10% de diferencia
        print(f"  🚨 VARIABLE POTENCIAL: '{col}' es un {mean_diff_pct*100:+.2f}% diferente en casos de fraude.")
    else:
        print(f"  - (Variable '{col}' no muestra gran separación: {mean_diff_pct*100:+.2f}%)")
```

    
    --- Paso 5: Análisis de Relación con el Target (Numérico) ---
    Comparando la media de variables clave entre Fraude (1) y No Fraude (0):
            claimed_amount_w  claim_to_premium_ratio_w  prev_claims_365d  days_since_last_claim  reporting_lag_days
    target                                                                                                         
    0          112127.949772                  0.603107          1.152873            4421.557625           20.057838
    1          242919.107623                  1.612850          1.338035            4051.183618           21.394209
    
    --- Hallazgos Preliminares ---
    Buscamos diferencias grandes entre la fila 0 y 1:
      🚨 VARIABLE POTENCIAL: 'claimed_amount_w' es un +116.64% diferente en casos de fraude.
      🚨 VARIABLE POTENCIAL: 'claim_to_premium_ratio_w' es un +167.42% diferente en casos de fraude.
      🚨 VARIABLE POTENCIAL: 'prev_claims_365d' es un +16.06% diferente en casos de fraude.
      - (Variable 'days_since_last_claim' no muestra gran separación: -8.38%)
      - (Variable 'reporting_lag_days' no muestra gran separación: +6.66%)
    


```python
print("\nGenerando Boxplots (Target vs. Variables)...")
plt.figure(figsize=(18, 6))

# Boxplot 1: Ratio Reclamo/Prima
plt.subplot(1, 3, 1)
sns.boxplot(data=abt, x='target', y='claim_to_premium_ratio_w', showfliers=False) # showfliers=False para ignorar outliers
plt.title('Ratio Reclamo/Prima vs Target')
plt.xlabel('Target (0=No Fraude, 1=Fraude)')

# Boxplot 2: Días desde último reclamo
plt.subplot(1, 3, 2)
sns.boxplot(data=abt, x='target', y='days_since_last_claim', showfliers=False)
plt.title('Días desde Último Reclamo vs Target')
plt.xlabel('Target (0=No Fraude, 1=Fraude)')

# Boxplot 3: Demora en la Denuncia (Variable Propia)
plt.subplot(1, 3, 3)
sns.boxplot(data=abt, x='target', y='reporting_lag_days', showfliers=False)
plt.title('Demora en Denuncia (días) vs Target')
plt.xlabel('Target (0=No Fraude, 1=Fraude)')

plt.tight_layout()
plt.show()

print("\n--- Interpretación de Boxplots ---")
print("Buscamos una diferencia clara en las medianas (la línea central de la caja) "
      "y poca superposición entre las cajas (el rango intercuartil). "
      "Si las cajas están en diferentes alturas, la variable es un buen predictor.")
```

    
    Generando Boxplots (Target vs. Variables)...
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_68_1.png)
    


    
    --- Interpretación de Boxplots ---
    Buscamos una diferencia clara en las medianas (la línea central de la caja) y poca superposición entre las cajas (el rango intercuartil). Si las cajas están en diferentes alturas, la variable es un buen predictor.
    


```python
import matplotlib.pyplot as plt
import seaborn as sns

# Establecemos un estilo visual agradable
sns.set_style("whitegrid")
print("--- Paso 5: Análisis Gráfico de Variables Creadas ---")

# --- 1. Variables Numéricas Clave ---
#    (Montos, Antigüedad, Días de Espera)
#    - Histograma: Muestra la forma de la distribución.
#    - Boxplot: Muestra si la mediana y el rango son diferentes entre Fraude y No Fraude.
# -----------------------------------------------------------

print("\n--- 1. Plots de Variables Numéricas Clave ---")
numeric_vars = [
    'claimed_amount_w',           # Monto (Winsorizado)
    'premium_annual_w',           # Prima (Winsorizada)
    'claim_to_premium_ratio_w',   # Ratio (Winsorizado)
    'customer_tenure_days',       # Antigüedad del cliente
    'vehicle_age_at_t0',          # Antigüedad del vehículo
    'reporting_lag_days',         # Demora en denunciar (Variable Propia)
    'days_since_last_claim'       # Días desde último reclamo
]

for var in numeric_vars:
    plt.figure(figsize=(14, 4))

    # Histograma (para ver la distribución)
    plt.subplot(1, 2, 1)
    sns.histplot(data=abt, x=var, kde=True, bins=50)
    plt.title(f'Histograma de {var}')

    # Boxplot (para ver la separación por target)
    plt.subplot(1, 2, 2)
    # Usamos showfliers=False para no mostrar outliers (ya los tratamos)
    sns.boxplot(data=abt, x='target', y=var, showfliers=False)
    plt.title(f'{var} vs. Target (0=No Fraude, 1=Fraude)')

    plt.tight_layout()
    plt.show()

# --- 2. Variables de Tasa y Riesgo ---
#    (Variables que creamos con Target Encoding o promedios de comportamiento)
# -----------------------------------------------------------------

print("\n--- 2. Plots de Variables de Tasa y Riesgo ---")
risk_vars = [
    'region_risk',                # Tasa de fraude de la región (Target Encoding)
    'province_risk',              # Tasa de fraude de la provincia (Target Encoding)
    'prev_out_of_region_rate',    # Tasa de reclamos "fuera de región"
    'prev_claims_rate',           # Tasa de reclamos (previos / antigüedad)
    'claims_density_normalized'   # Densidad de reclamos en el mes
]

for var in risk_vars:
    plt.figure(figsize=(14, 4))

    # Histograma
    plt.subplot(1, 2, 1)
    sns.histplot(data=abt, x=var, kde=True, bins=50)
    plt.title(f'Histograma de {var}')

    # Boxplot
    plt.subplot(1, 2, 2)
    sns.boxplot(data=abt, x='target', y=var, showfliers=False)
    plt.title(f'{var} vs. Target')

    plt.tight_layout()
    plt.show()

# --- 3. Variables de Conteo (Discretas) ---
#    (Número de reclamos previos)
#    - Countplot: Muestra cuántos clientes tienen 0, 1, 2... reclamos previos.
#    - Boxplot: Muestra si los fraudulentos tienen más reclamos previos.
# -------------------------------------------------------------

print("\n--- 3. Plots de Variables de Conteo (Historial) ---")
count_vars = ['prev_claims_30d', 'prev_claims_90d', 'prev_claims_180d', 'prev_claims_365d']

for var in count_vars:
    plt.figure(figsize=(14, 4))

    # Countplot (para ver la frecuencia)
    plt.subplot(1, 2, 1)
    sns.countplot(data=abt, x=var)
    plt.title(f'Frecuencia de {var}')
    # Limitamos el eje X para mejor visibilidad si hay outliers
    if abt[var].max() > 10:
        plt.xlim(-1, 10)

    # Boxplot
    plt.subplot(1, 2, 2)
    sns.boxplot(data=abt, x='target', y=var, showfliers=False)
    plt.title(f'{var} vs. Target')

    plt.tight_layout()
    plt.show()
```

    --- Paso 5: Análisis Gráfico de Variables Creadas ---
    
    --- 1. Plots de Variables Numéricas Clave ---
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_1.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_2.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_3.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_4.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_5.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_6.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_7.png)
    


    
    --- 2. Plots de Variables de Tasa y Riesgo ---
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_9.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_10.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_11.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_12.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_13.png)
    


    
    --- 3. Plots de Variables de Conteo (Historial) ---
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_15.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_16.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_17.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_69_18.png)
    



```python
# --- PARCHE: Creando la variable 'is_out_of_region' ---
print("Creando la variable 'is_out_of_region' que faltaba...")

try:
    # Esta variable compara la región del accidente con la región de la póliza
    abt['is_out_of_region'] = (abt['accident_region'] != abt['region']).astype(int)
    print("Variable 'is_out_of_region' creada/recreada.")
except KeyError as e:
    print(f"Error al crear 'is_out_of_region': {e}")
    print("Asegúrate de que 'accident_region' y 'region' existan en tu ABT.")
```

    Creando la variable 'is_out_of_region' que faltaba...
    Variable 'is_out_of_region' creada/recreada.
    


```python
# --- 4. Plots de Variables Categóricas y Banderas (Flags) --- (Ejecutar de nuevo)
print("\n--- 4. Plots de Variables Categóricas y Banderas (Flags) ---")
import matplotlib.pyplot as plt
import seaborn as sns
# Lista de variables a graficar
flag_vars = [
    'injury_related',             # 1 si hubo lesión, 0 si no
    'prev_high_claim_flag',       # 1 si tuvo reclamo "alto" previo
    'is_out_of_region',           # 1 si el accidente fue fuera de la región
    'premium_quartile'            # Categoría de prima (Q1, Q2, Q3, Q4)
]

for var in flag_vars:
    plt.figure(figsize=(8, 5))

    # Usamos 'histplot' que SÍ soporta 'multiple="fill"' para porcentajes
    sns.histplot(data=abt, x=var, hue='target', multiple="fill", stat="proportion", shrink=0.8)

    plt.title(f'Tasa de Fraude (Target=1) por {var}')
    plt.ylabel('Proporción')

    # Línea de tasa de fraude base
    plt.axhline(abt['target'].mean(), color='red', linestyle='--', label=f'Tasa Base ({abt["target"].mean():.1%})')
    plt.legend(loc='upper right')

    plt.show()

print("\n--- Interpretación de Gráficos de Tasa de Fraude ---")
print("Este gráfico muestra, para cada categoría, qué proporción fue fraude (1) vs. no fraude (0).")
print("Una variable es un buen predictor si la altura del color 'fraude' es muy diferente a la línea roja.")
```

    
    --- 4. Plots de Variables Categóricas y Banderas (Flags) ---
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_71_1.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_71_2.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_71_3.png)
    



    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_71_4.png)
    


    
    --- Interpretación de Gráficos de Tasa de Fraude ---
    Este gráfico muestra, para cada categoría, qué proporción fue fraude (1) vs. no fraude (0).
    Una variable es un buen predictor si la altura del color 'fraude' es muy diferente a la línea roja.
    


```python
import matplotlib.pyplot as plt
import seaborn as sns

# Establecemos un estilo visual
sns.set_style("whitegrid")

print("--- Gráfico Countplot para 'injury_related' (separado por Target) ---")

# --- Verificación de Seguridad ---
# Nos aseguramos de que la columna 'injury_related' exista
if 'injury_related' in abt.columns:

    plt.figure(figsize=(8, 6))

    # Creamos el countplot:
    # x='injury_related' -> Pone "0" y "1" en el eje X
    # hue='target'       -> Separa cada barra en dos colores (0=No Fraude, 1=Fraude)
    sns.countplot(data=abt, x='injury_related', hue='target')

    plt.title('Conteo de Siniestros por "injury_related"\n(Separado por Target)', fontsize=14)
    plt.xlabel('¿Hubo Lesión? (0 = No, 1 = Sí)', fontsize=12)
    plt.ylabel('Cantidad de Siniestros (Conteo)', fontsize=12)

    # Mejoramos la leyenda para que sea más clara
    L = plt.legend(title='Target (Fraude)')
    L.get_texts()[0].set_text('0 - No Fraude')
    L.get_texts()[1].set_text('1 - Fraude')

    plt.show()

else:
    print("--- ¡ERROR! ---")
    print("La columna 'injury_related' no se encontró en tu ABT.")
    print("Esto significa que la celda de 'Re-construcción de la ABT' (Paso 1) no se ejecutó correctamente.")
    print("Por favor, vuelve a ejecutar esa celda primero y luego esta.")
```

    --- Gráfico Countplot para 'injury_related' (separado por Target) ---
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_72_1.png)
    



```python
import matplotlib.pyplot as plt
import seaborn as sns

# Set a visual style
sns.set_style("whitegrid")

print("--- Gráfico Countplot para 'is_out_of_region' (separado por Target) ---")

# --- Safety Check ---
# Make sure the 'is_out_of_region' column exists
if 'is_out_of_region' in abt.columns:

    plt.figure(figsize=(8, 6))

    # Create the countplot:
    # x='is_out_of_region' -> Puts "0" and "1" on the X-axis
    # hue='target'         -> Splits each bar into two colors (0=No Fraud, 1=Fraud)
    sns.countplot(data=abt, x='is_out_of_region', hue='target')

    plt.title('Conteo de Siniestros por "Fuera de Región"\n(Separado por Target)', fontsize=14)
    plt.xlabel('¿Accidente Fuera de la Región de la Póliza? (0 = No, 1 = Sí)', fontsize=12)
    plt.ylabel('Cantidad de Siniestros (Conteo)', fontsize=12)

    # Improve the legend to be clearer
    L = plt.legend(title='Target (Fraude)')
    L.get_texts()[0].set_text('0 - No Fraude')
    L.get_texts()[1].set_text('1 - Fraude')

    plt.show()

else:
    print("--- ¡ERROR! ---")
    print("La columna 'is_out_of_region' no se encontró en tu ABT.")
    print("Por favor, ejecuta primero la celda de 'Re-construcción de la ABT' y luego esta.")
```

    --- Gráfico Countplot para 'is_out_of_region' (separado por Target) ---
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_73_1.png)
    



```python
import matplotlib.pyplot as plt
import seaborn as sns

# Establecemos un estilo visual
sns.set_style("whitegrid")

print("--- Gráfico Countplot para 'prev_high_claim_flag' (separado por Target) ---")

# --- Verificación de Seguridad ---
# Nos aseguramos de que la columna 'prev_high_claim_flag' exista
if 'prev_high_claim_flag' in abt.columns:

    plt.figure(figsize=(8, 6))

    # Creamos el countplot:
    # x='prev_high_claim_flag' -> Pone "0" y "1" en el eje X
    # hue='target'             -> Separa cada barra en dos colores (0=No Fraude, 1=Fraude)
    sns.countplot(data=abt, x='prev_high_claim_flag', hue='target')

    plt.title('Conteo de Siniestros por "Flag de Reclamo Alto Previo"\n(Separado por Target)', fontsize=14)
    plt.xlabel('¿Tuvo un Reclamo Alto en el Pasado? (0 = No, 1 = Sí)', fontsize=12)
    plt.ylabel('Cantidad de Siniestros (Conteo)', fontsize=12)

    # Mejoramos la leyenda para que sea más clara
    L = plt.legend(title='Target (Fraude)')
    L.get_texts()[0].set_text('0 - No Fraude')
    L.get_texts()[1].set_text('1 - Fraude')

    plt.show()

else:
    print("--- ¡ERROR! ---")
    print("La columna 'prev_high_claim_flag' no se encontró en tu ABT.")
    print("Esto significa que la celda de 'Re-construcción de la ABT' (Paso 1) no se ejecutó correctamente.")
    print("Por favor, vuelve a ejecutar esa celda primero y luego esta.")
```

    --- Gráfico Countplot para 'prev_high_claim_flag' (separado por Target) ---
    


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_74_1.png)
    


# MODELO



```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

print("--- Paso 1: Preparación de Datos para Modelado ---")

# --- A. Definir Features (X) y Target (y) ---

# 1. El Target (y) es la columna 'target'
y = abt['target']

# 2. Las Features (X) son TODAS las columnas numéricas que creamos,
#    excepto el target y las columnas "raw" que reemplazamos (ej. 'claimed_amount')
print("Seleccionando features numéricas...")
X = abt.select_dtypes(include=np.number)

# 3. Lista de columnas numéricas que NO son features (son targets o data cruda)
non_feature_cols = [
    'target',
    'fraud_flag',
    'claimed_amount',             # Usamos 'claimed_amount_w'
    'premium_annual',             # Usamos 'premium_annual_w'
    'claim_to_premium_ratio'      # Usamos 'claim_to_premium_ratio_w'
]

# 4. Filtramos X para quedarnos solo con las features finales
final_feature_list = X.columns.drop(non_feature_cols, errors='ignore')
X = X[final_feature_list]

print(f"ABT lista para modelar con {len(X.columns)} features (columnas).")
print(f"Total de NaNs en X (debe ser 0): {X.isna().sum().sum()}")


# --- B. Split Temporal (NO ALEATORIO) ---
print("\n--- Paso 2: Realizando Split Temporal ---")

# Como exige el enunciado, entrenamos con lo más antiguo
# y probamos con lo más nuevo.
# Usamos los últimos 3 meses (Mar, Abr, May 2025) como set de prueba.
split_date = pd.to_datetime('2025-03-01')
abt_t0 = pd.to_datetime(abt['t0']) # Aseguramos que 't0' sea datetime

# Índices de entrenamiento y prueba
train_index = abt[abt_t0 < split_date].index
test_index = abt[abt_t0 >= split_date].index

# Creamos los sets
X_train, X_test = X.loc[train_index], X.loc[test_index]
y_train, y_test = y.loc[train_index], y.loc[test_index]

print(f"Total de filas: {len(X)}")
print(f"Filas de Entrenamiento (antes de {split_date.date()}): {len(X_train)}")
print(f"Filas de Prueba (después de {split_date.date()}): {len(X_test)}")
print(f"Tasa de fraude en Test: {y_test.mean():.2%}")
```

    --- Paso 1: Preparación de Datos para Modelado ---
    Seleccionando features numéricas...
    ABT lista para modelar con 34 features (columnas).
    Total de NaNs en X (debe ser 0): 0
    
    --- Paso 2: Realizando Split Temporal ---
    Total de filas: 48614
    Filas de Entrenamiento (antes de 2025-03-01): 24728
    Filas de Prueba (después de 2025-03-01): 23886
    Tasa de fraude en Test: 8.42%
    


```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

print("\n--- Modelo 1: Regresión Logística ---")

# Creamos un Pipeline: Escalar -> Modelo
lr_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(
        random_state=2025,
        class_weight='balanced',
        max_iter=1000
    ))
])

# Entrenar
print("Entrenando...")
lr_pipeline.fit(X_train, y_train)

# Predecir
y_pred_lr = lr_pipeline.predict(X_test)
y_proba_lr = lr_pipeline.predict_proba(X_test)[:, 1] # Probabilidad de fraude

# Evaluar
print("\n--- Evaluación (Regresión Logística) ---")
print(confusion_matrix(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr, target_names=['No Fraude (0)', 'Fraude (1)']))
print(f"ROC AUC: {roc_auc_score(y_test, y_proba_lr):.4f}")
```

    
    --- Modelo 1: Regresión Logística ---
    Entrenando...
    
    --- Evaluación (Regresión Logística) ---
    [[18130  3745]
     [  733  1278]]
                   precision    recall  f1-score   support
    
    No Fraude (0)       0.96      0.83      0.89     21875
       Fraude (1)       0.25      0.64      0.36      2011
    
         accuracy                           0.81     23886
        macro avg       0.61      0.73      0.63     23886
     weighted avg       0.90      0.81      0.85     23886
    
    ROC AUC: 0.7992
    


```python
from sklearn.tree import DecisionTreeClassifier

print("\n--- Modelo 2: Árbol de Decisión ---")

# Creamos el modelo
dt_model = DecisionTreeClassifier(
    random_state=2025,
    class_weight='balanced',
    max_depth=5
)

# Entrenar
print("Entrenando...")
dt_model.fit(X_train, y_train)

# Predecir
y_pred_dt = dt_model.predict(X_test)
y_proba_dt = dt_model.predict_proba(X_test)[:, 1]

# Evaluar
print("\n--- Evaluación (Árbol de Decisión) ---")
print(confusion_matrix(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt, target_names=['No Fraude (0)', 'Fraude (1)']))
print(f"ROC AUC: {roc_auc_score(y_test, y_proba_dt):.4f}")

# Features más importantes
print("\n--- Features Más Importantes ---")
imp_dt = pd.Series(dt_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print(imp_dt.head(10).to_string())
```

    
    --- Modelo 2: Árbol de Decisión ---
    Entrenando...
    
    --- Evaluación (Árbol de Decisión) ---
    [[18051  3824]
     [  759  1252]]
                   precision    recall  f1-score   support
    
    No Fraude (0)       0.96      0.83      0.89     21875
       Fraude (1)       0.25      0.62      0.35      2011
    
         accuracy                           0.81     23886
        macro avg       0.60      0.72      0.62     23886
     weighted avg       0.90      0.81      0.84     23886
    
    ROC AUC: 0.7760
    
    --- Features Más Importantes ---
    claim_to_premium_ratio_w    0.908796
    vehicle_year                0.016843
    customer_tenure_days        0.013511
    province_risk               0.011019
    region_risk                 0.009432
    age_years                   0.006441
    prev_claims_rate            0.006352
    injury_related              0.006258
    premium_per_year            0.005323
    prev_type_Collision         0.005167
    


```python
from xgboost import XGBClassifier

print("\n--- Modelo 3: XGBoost ---")

# Calcular peso para desbalanceo
imbalance_ratio = (y_train == 0).sum() / (y_train == 1).sum()
print(f"Scale Pos Weight: {imbalance_ratio:.2f}")

# Crear el modelo
xgb_model = XGBClassifier(
    random_state=2025,
    scale_pos_weight=imbalance_ratio,
    eval_metric='logloss',
    use_label_encoder=False # Configuración moderna
)

# Entrenar
print("Entrenando (puede tardar un poco)...")
xgb_model.fit(X_train, y_train)

# Predecir
y_pred_xgb = xgb_model.predict(X_test)
y_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]

# Evaluar
print("\n--- Evaluación (XGBoost) ---")
print(confusion_matrix(y_test, y_pred_xgb))
print(classification_report(y_test, y_pred_xgb, target_names=['No Fraude (0)', 'Fraude (1)']))
print(f"ROC AUC: {roc_auc_score(y_test, y_proba_xgb):.4f}")

# Features más importantes
print("\n--- Features Más Importantes ---")
imp_xgb = pd.Series(xgb_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print(imp_xgb.head(10).to_string())
```

    
    --- Modelo 3: XGBoost ---
    Scale Pos Weight: 11.18
    Entrenando (puede tardar un poco)...
    

    C:\Users\tomas\PycharmProjects\pythonProject5\Analitica 2\.venv\Lib\site-packages\xgboost\training.py:199: UserWarning: [18:55:04] WARNING: C:\actions-runner\_work\xgboost\xgboost\src\learner.cc:790: 
    Parameters: { "use_label_encoder" } are not used.
    
      bst.update(dtrain, iteration=i, fobj=obj)
    

    
    --- Evaluación (XGBoost) ---
    [[20155  1720]
     [ 1177   834]]
                   precision    recall  f1-score   support
    
    No Fraude (0)       0.94      0.92      0.93     21875
       Fraude (1)       0.33      0.41      0.37      2011
    
         accuracy                           0.88     23886
        macro avg       0.64      0.67      0.65     23886
     weighted avg       0.89      0.88      0.89     23886
    
    ROC AUC: 0.7320
    
    --- Features Más Importantes ---
    claim_to_premium_ratio_w       0.171172
    injury_related                 0.033774
    premium_annual_w               0.033638
    region_risk                    0.030593
    prev_claims_median             0.029186
    province_risk                  0.028752
    prev_claims_90d                0.027972
    prev_type_Glass                0.027887
    premium_per_year               0.027864
    is_full_coverage_on_old_car    0.027612
    


```python
from sklearn.metrics import classification_report, confusion_matrix

print("--- Ajuste del Umbral de Decisión para XGBoost ---")

# --- PASO 1: Obtener las Probabilidades ---
# Ya tenemos las probabilidades de fraude predichas para el test set:
# y_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]

# --- PASO 2: Definir los Umbrales a Probar ---
# Probaremos umbrales desde 0.1 hasta 0.5
thresholds = np.arange(0.1, 0.51, 0.05) # Umbrales: 0.1, 0.15, 0.2, ..., 0.5

print(f"Probando umbrales: {thresholds}")
print("-" * 50)

# --- PASO 3: Iterar y Evaluar ---
for threshold in thresholds:
    print(f"Evaluando con Umbral = {threshold:.2f}")

    # --- LÍNEA CLAVE DE AJUSTE ---
    # Aquí aplicamos el umbral:
    # Si la probabilidad es >= threshold, predecimos 1 (Fraude), sino 0.
    y_pred_adjusted = (y_proba_xgb >= threshold).astype(int)
    # -----------------------------

    # --- LÍNEAS CLAVE DE EVALUACIÓN ---
    # Calculamos y mostramos las métricas CON el nuevo umbral
    print("Matriz de Confusión Ajustada:")
    print(confusion_matrix(y_test, y_pred_adjusted))
    print("\nReporte de Clasificación Ajustado:")
    print(classification_report(y_test, y_pred_adjusted, target_names=['No Fraude (0)', 'Fraude (1)']))
    # ------------------------------------

    print("-" * 50)

print("--- ¿Cómo elegir el mejor umbral? ---")
print("1. Mira el 'Recall' para la clase 'Fraude (1)' en cada reporte.")
print("2. Elige el umbral que te dé un Recall aceptable (ej. > 70%, 80%?)")
print("3. Considera también la 'Precision' para 'Fraude (1)'. Bajar el umbral sube el Recall pero baja la Precision (más falsos positivos).")
print("4. Busca un balance entre Recall y Precision según las necesidades del negocio (¿es peor dejar pasar un fraude o investigar un caso que no lo era?).")
```

    --- Ajuste del Umbral de Decisión para XGBoost ---
    Probando umbrales: [0.1  0.15 0.2  0.25 0.3  0.35 0.4  0.45 0.5 ]
    --------------------------------------------------
    Evaluando con Umbral = 0.10
    Matriz de Confusión Ajustada:
    [[12278  9597]
     [  525  1486]]
    
    Reporte de Clasificación Ajustado:
                   precision    recall  f1-score   support
    
    No Fraude (0)       0.96      0.56      0.71     21875
       Fraude (1)       0.13      0.74      0.23      2011
    
         accuracy                           0.58     23886
        macro avg       0.55      0.65      0.47     23886
     weighted avg       0.89      0.58      0.67     23886
    
    --------------------------------------------------
    Evaluando con Umbral = 0.15
    Matriz de Confusión Ajustada:
    [[14391  7484]
     [  650  1361]]
    
    Reporte de Clasificación Ajustado:
                   precision    recall  f1-score   support
    
    No Fraude (0)       0.96      0.66      0.78     21875
       Fraude (1)       0.15      0.68      0.25      2011
    
         accuracy                           0.66     23886
        macro avg       0.56      0.67      0.52     23886
     weighted avg       0.89      0.66      0.74     23886
    
    --------------------------------------------------
    Evaluando con Umbral = 0.20
    Matriz de Confusión Ajustada:
    [[15977  5898]
     [  766  1245]]
    
    Reporte de Clasificación Ajustado:
                   precision    recall  f1-score   support
    
    No Fraude (0)       0.95      0.73      0.83     21875
       Fraude (1)       0.17      0.62      0.27      2011
    
         accuracy                           0.72     23886
        macro avg       0.56      0.67      0.55     23886
     weighted avg       0.89      0.72      0.78     23886
    
    --------------------------------------------------
    Evaluando con Umbral = 0.25
    Matriz de Confusión Ajustada:
    [[17114  4761]
     [  849  1162]]
    
    Reporte de Clasificación Ajustado:
                   precision    recall  f1-score   support
    
    No Fraude (0)       0.95      0.78      0.86     21875
       Fraude (1)       0.20      0.58      0.29      2011
    
         accuracy                           0.77     23886
        macro avg       0.57      0.68      0.58     23886
     weighted avg       0.89      0.77      0.81     23886
    
    --------------------------------------------------
    Evaluando con Umbral = 0.30
    Matriz de Confusión Ajustada:
    [[18007  3868]
     [  937  1074]]
    
    Reporte de Clasificación Ajustado:
                   precision    recall  f1-score   support
    
    No Fraude (0)       0.95      0.82      0.88     21875
       Fraude (1)       0.22      0.53      0.31      2011
    
         accuracy                           0.80     23886
        macro avg       0.58      0.68      0.60     23886
     weighted avg       0.89      0.80      0.83     23886
    
    --------------------------------------------------
    Evaluando con Umbral = 0.35
    Matriz de Confusión Ajustada:
    [[18698  3177]
     [ 1011  1000]]
    
    Reporte de Clasificación Ajustado:
                   precision    recall  f1-score   support
    
    No Fraude (0)       0.95      0.85      0.90     21875
       Fraude (1)       0.24      0.50      0.32      2011
    
         accuracy                           0.82     23886
        macro avg       0.59      0.68      0.61     23886
     weighted avg       0.89      0.82      0.85     23886
    
    --------------------------------------------------
    Evaluando con Umbral = 0.40
    Matriz de Confusión Ajustada:
    [[19255  2620]
     [ 1060   951]]
    
    Reporte de Clasificación Ajustado:
                   precision    recall  f1-score   support
    
    No Fraude (0)       0.95      0.88      0.91     21875
       Fraude (1)       0.27      0.47      0.34      2011
    
         accuracy                           0.85     23886
        macro avg       0.61      0.68      0.63     23886
     weighted avg       0.89      0.85      0.86     23886
    
    --------------------------------------------------
    Evaluando con Umbral = 0.45
    Matriz de Confusión Ajustada:
    [[19760  2115]
     [ 1119   892]]
    
    Reporte de Clasificación Ajustado:
                   precision    recall  f1-score   support
    
    No Fraude (0)       0.95      0.90      0.92     21875
       Fraude (1)       0.30      0.44      0.36      2011
    
         accuracy                           0.86     23886
        macro avg       0.62      0.67      0.64     23886
     weighted avg       0.89      0.86      0.88     23886
    
    --------------------------------------------------
    Evaluando con Umbral = 0.50
    Matriz de Confusión Ajustada:
    [[20155  1720]
     [ 1177   834]]
    
    Reporte de Clasificación Ajustado:
                   precision    recall  f1-score   support
    
    No Fraude (0)       0.94      0.92      0.93     21875
       Fraude (1)       0.33      0.41      0.37      2011
    
         accuracy                           0.88     23886
        macro avg       0.64      0.67      0.65     23886
     weighted avg       0.89      0.88      0.89     23886
    
    --------------------------------------------------
    --- ¿Cómo elegir el mejor umbral? ---
    1. Mira el 'Recall' para la clase 'Fraude (1)' en cada reporte.
    2. Elige el umbral que te dé un Recall aceptable (ej. > 70%, 80%?)
    3. Considera también la 'Precision' para 'Fraude (1)'. Bajar el umbral sube el Recall pero baja la Precision (más falsos positivos).
    4. Busca un balance entre Recall y Precision según las necesidades del negocio (¿es peor dejar pasar un fraude o investigar un caso que no lo era?).
    


```python
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# 1. Recolectamos los datos de tus resultados para la clase "Fraude (1)"
data = {
    'threshold': [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
    'precision': [0.13, 0.15, 0.17, 0.20, 0.22, 0.24, 0.27, 0.30, 0.33],
    'recall':    [0.74, 0.68, 0.62, 0.58, 0.53, 0.50, 0.47, 0.44, 0.41],
    'f1_score':  [0.23, 0.25, 0.27, 0.29, 0.31, 0.32, 0.34, 0.36, 0.37]
}
metrics_df = pd.DataFrame(data)

# 2. Creamos el gráfico
plt.style.use('seaborn-v0_8-whitegrid')
plt.figure(figsize=(10, 6))

# Dibujamos una línea para cada métrica
plt.plot(metrics_df['threshold'], metrics_df['precision'], marker='o', linestyle='--', label='Precisión (Fraude)')
plt.plot(metrics_df['threshold'], metrics_df['recall'], marker='o', linestyle='-', label='Recall (Fraude)')
plt.plot(metrics_df['threshold'], metrics_df['f1_score'], marker='o', linestyle=':', label='F1-Score (Fraude)')

# 3. Añadimos títulos y etiquetas para mayor claridad
plt.title('Trade-Off de Métricas vs. Umbral de Decisión (XGBoost)', fontsize=16)
plt.xlabel('Umbral de Decisión (Threshold)', fontsize=12)
plt.ylabel('Puntaje (Score)', fontsize=12)
plt.xticks(metrics_df['threshold']) # Aseguramos que todos los umbrales aparezcan en el eje X
plt.legend(fontsize=12)
plt.ylim(0, 1) # El puntaje va de 0 a 1

# Opcional: Resaltar un punto de interés
# Por ejemplo, el umbral de 0.20 que da un buen Recall
plt.axvline(x=0.20, color='r', linestyle='--', alpha=0.7, label='Umbral de interés (0.20)')
plt.legend()


plt.show()
```


    
![png](TP_ABT_CONY1_files/TP_ABT_CONY1_81_0.png)
    


La precisión indica qué proporción de los reclamos marcados como fraude son realmente fraudulentos. Un valor alto implica que el modelo comete pocos falsos positivos.
El recall muestra qué porcentaje de los fraudes reales logra detectar el modelo. Un valor alto implica que el modelo deja escapar pocos fraudes.
El F1-score combina ambas métricas y mide el equilibrio entre precisión y recall.

En el gráfico se observa el comportamiento típico de un modelo de clasificación binaria:

Cuando el umbral es bajo (por ejemplo 0.10 o 0.15), el modelo clasifica más casos como fraude. Esto aumenta el recall (detecta más fraudes), pero reduce la precisión (más falsos positivos).

Cuando el umbral es alto (por ejemplo 0.40 o 0.50), el modelo se vuelve más estricto. Aumenta la precisión, pero disminuye el recall porque deja pasar más fraudes sin detectar.

En este caso, el interés principal es minimizar las pérdidas económicas por fraude, lo que significa que es más importante detectar la mayor cantidad posible de fraudes (recall alto), aunque se generen algunos falsos positivos adicionales. Cada fraude no detectado implica una pérdida directa, mientras que investigar un reclamo que finalmente no sea fraude tiene un costo mucho menor.

Analizando los resultados, con un umbral de 0.10 el modelo alcanza un recall del 74 % pero una precisión muy baja (13 %). En cambio, con un umbral de 0.20 el recall se mantiene relativamente alto (62 %) y la precisión mejora levemente (17 %). A partir de umbrales más altos, el recall cae rápidamente (por ejemplo, 41 % con umbral 0.50), lo que implica que el modelo dejaría pasar más de la mitad de los fraudes.

Por lo tanto, el umbral de 0.20 representa un punto de equilibrio razonable entre detección de fraudes y nivel de falsos positivos. Este umbral permite captar más del 60 % de los casos de fraude con un nivel de precisión aceptable, y evita la caída pronunciada del recall que se observa al incrementar el umbral. Desde una perspectiva de negocio, elegir un umbral cercano a 0.20 maximiza la cantidad de fraudes detectados y, por ende, contribuye a reducir las pérdidas económicas asociadas.


### En una frase

La **ABT** es la mesa donde convergen **historia, contexto y lógica temporal**: cruzamos todas las tablas en el grano del siniestro, destilamos **señales previas a la denuncia**, armamos un **target** con eventos posteriores, blindamos contra **leakage**, y recién ahí dejamos una base lista para que un modelo básico nos ayude a separar **ruido** de **patrones de fraude**.


---
## Entregables

1. **Notebook** con todas las secciones: EDA → Target → Ventanas → Features (as‑of) → **Validador de leakage** → **ABT** → Modelo → Insights.  

   **Script reproducible** con semilla fija y pruebas de antifuga (unit tests simples o asserts).

2. **Archivo ABT** (`abt.csv` o `abt.parquet`): una fila por claim_id, con diccionario de variables derivadas y marca clara de cuáles usan “histórico a t0”.
**Target (fraud_flag)** construido por reglas descriptas.

3. **Informe corto o Presentación**  que resuma metodología, Data Quality (Duplicados, nulos, rangos, ventanas temporales), validación de leakage (evidencia de que X no usa info post-t0.), tipo de variables creadas, distribucion de alguna variables relevante y descritivo de la ABT Final.

4. **Historial de Prompts** de consultas a IA


```python
import os

# --- 1. Definición de la función (Modificada para ser más robusta) ---
# La definimos aquí para asegurarnos de que la sesión la conozca.

def save_data(abt, file_name):
    """
    Guarda un DataFrame en la carpeta 'Content/outputs/',
    creando la carpeta si no existe.
    """
    output_dir = 'Content/outputs/'

    # Asegurarse de que el directorio de salida exista
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Directorio creado en: {output_dir}")

    # Crear la ruta completa del archivo
    path = os.path.join(output_dir, file_name)

    # Guardar el DataFrame como CSV
    abt.to_csv(path, index=False)
    print(f"¡Archivo guardado exitosamente en: {path}!")

# --- 2. Ejecución para guardar el archivo ---
# Esto asume que la variable 'df_abt' ya existe
# (creada en tu celda [26])

try:
    print(f"Guardando ABT (shape: {abt.shape})...")
    save_data(abt, 'abt.csv')
except NameError:
    print("\n--- ERROR ---")
    print("El DataFrame 'df_abt' no está definido.")
    print("Por favor, asegúrate de haber ejecutado la celda [26] (que crea 'df_abt') y luego vuelve a ejecutar esta celda.")
```

    Guardando ABT (shape: (48614, 67))...
    ¡Archivo guardado exitosamente en: Content/outputs/abt.csv!
    

---
## Apéndice — ¿Cómo calcular el hash (sha256) de la ABT?

Al finalizar la construcción de tu ABT, además de guardar el archivo (abt.csv o abt.parquet), es obligatorio calcular un hash sha256.

Un hash es una “huella digital” del archivo: si cambias aunque sea un byte, el código cambia completamente. Esto nos asegura reproducibilidad

El procedimiento es sencillo:



```python
import hashlib

def sha256_of_file(filepath):
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha.update(chunk)
    return sha.hexdigest()

# Usalo así:
hash_value = sha256_of_file("ABT.csv")
print(f"🔒 SHA-256: {hash_value}")


```


```python
import hashlib

# --- 1. Definir la ruta del archivo ---
# (Debe ser la misma ruta que usaste para guardarlo)
file_path = 'Content/outputs/abt.csv'

# --- 2. Calcular el hash SHA-256 ---
sha256_hash = hashlib.sha256()

try:
    with open(file_path, "rb") as f:
        # Leer el archivo en bloques para no sobrecargar la memoria
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)

    # Obtener el hash final en formato hexadecimal
    file_hash = sha256_hash.hexdigest()

    print(f"✅ Cálculo exitoso.")
    print(f"   Archivo: {file_path}")
    print(f"   Hash SHA-256: {file_hash}")

except FileNotFoundError:
    print(f"---  ERROR ---")
    print(f"No se encontró el archivo en la ruta: {file_path}")
    print("Por favor, asegúrate de haber ejecutado la celda anterior que guarda 'abt.csv'.")
except Exception as e:
    print(f"Ocurrió un error inesperado: {e}")
```

    ✅ Cálculo exitoso.
       Archivo: Content/outputs/abt.csv
       Hash SHA-256: 6642610a2d62b433aa5cf34eb8dfa0bcb32658ac5d49a9507af77f029b3bcf88
    

La salida será algo así:

Filas: 20000  Columnas: 45  
SHA256: 3a7bd3e2360adf6...c5b7


Al entregar el TP, incluí este hash junto con la cantidad de filas y columnas de tu ABT en el informe.
