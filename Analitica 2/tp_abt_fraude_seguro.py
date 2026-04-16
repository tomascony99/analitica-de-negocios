#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TP Final - Construcción de una ABT para Análisis de Fraude en Seguros
Basado en la clase "Preparación de Datos" (ABT, leakage) y los notebooks de Cohortes/Leakage.
Autor: (completa tu nombre)
Fecha: autogenerado

Qué hace:
1) Lee tablas mínimas necesarias: claims, unsuccessful_claims, fraud_identification, payments.
2) Define t0 = report_date para cada claim_id.
3) Define el TARGET (y=1 fraude) si ocurre cualquiera de los eventos en (t0, t0+RESULT_DAYS]:
   - unsuccessful_claims.reason == 'SuspectedFraud'
   - fraud_identification.status == 'ConfirmedFraud'
   - payments.payment_type == 'Recovery' y payments.recovery_reason == 'Fraud'
4) Construye una ABT "one-row-per-claim" con features calculadas SOLO con datos <= t0 (anti-leakage).
5) Genera archivos:
   - abt_fraude.csv
   - diccionario_abt.csv (descripcion breve de features)
   - auditoria_leakage.txt (chequeos de leakage y conteos)
6) Parámetros de ventana:
   - OBS_DAYS (por defecto 180 días previos a t0)
   - RESULT_DAYS (por defecto 90 días posteriores a t0)
   
Requisitos mínimos de columnas (por tabla):
- claims:      claim_id, report_date, customer_id (opcional pero recomendado), amount (opcional)
- unsuccessful_claims: claim_id, reason, <fecha_*>
- fraud_identification: claim_id, status, <fecha_*>
- payments:    claim_id, payment_type, recovery_reason (opcional), <fecha_*>, amount (opcional)

El script intenta autodetectar el nombre de columna de fecha en tablas auxiliares si se llama
algo como 'date', 'fecha', 'rejection_date', 'status_date', 'payment_date', etc.
Si tus archivos tienen otros nombres de columnas, ajusta el mapeo MANUAL_COL_DATES abajo.
"""

import os
import sys
import re
import json
from datetime import datetime, timedelta
from typing import Optional, List, Dict

import pandas as pd
import numpy as np

# ----------------------------- Parámetros generales -----------------------------
# Carpeta donde están los CSV (ajústala a tu PC)
DATA_DIR = os.environ.get("TP_DATA_DIR", "./datos")

# Nombres de archivos (ajusta si difieren)
FILES = {
    "claims": "claims.csv",
    "unsuccessful": "unsuccessful_claims.csv",
    "fraud_id": "fraud_identification.csv",
    "payments": "payments.csv"
}

# Ventanas de tiempo
OBS_DAYS = int(os.environ.get("OBS_DAYS", "180"))
RESULT_DAYS = int(os.environ.get("RESULT_DAYS", "90"))

# Mapeo manual (si necesitás forzar nombre de columna de fecha por tabla)
# Dejar en None para autodetección
MANUAL_COL_DATES: Dict[str, Optional[str]] = {
    "claims": "report_date",
    "unsuccessful": None,     # ej. "rejection_date"
    "fraud_id": None,         # ej. "status_date"
    "payments": None          # ej. "payment_date"
}

# Codificaciones a intentar al leer CSV
ENCODINGS = ["utf-8", "latin-1", "cp1252"]

# ----------------------------- Utilidades -----------------------------
def _read_csv_smart(path: str) -> pd.DataFrame:
    last_err = None
    for enc in ENCODINGS:
        try:
            df = pd.read_csv(path, encoding=enc)
            return df
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"No se pudo leer {path}. Último error: {last_err}")

def _find_date_col(df: pd.DataFrame, preferred: Optional[str]=None) -> Optional[str]:
    if preferred and preferred in df.columns:
        return preferred
    # Buscar por patrones comunes
    candidates = [c for c in df.columns if re.search(r"(date|fecha|_dt|_date)$", str(c), flags=re.I)]
    if candidates:
        # Preferir columnas cortas / payment_date / status_date / rejection_date / created_date
        order = ["report_date","payment_date","status_date","rejection_date","created_date","date","fecha"]
        ranked = sorted(candidates, key=lambda x: (order.index(x) if x in order else 999, len(x)))
        return ranked[0]
    # fallback: si hay dtype datetime
    for c in df.columns:
        if np.issubdtype(df[c].dtype, np.datetime64):
            return c
    return None

def _to_datetime_safe(s: pd.Series) -> pd.Series:
    # intenta parseo robusto de fechas
    if np.issubdtype(s.dtype, np.datetime64):
        return s
    return pd.to_datetime(s, errors="coerce", dayfirst=True, infer_datetime_format=True)

def _exists(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns

def _num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series([], dtype=float)

def _coalesce_cols(df: pd.DataFrame, names: List[str]) -> Optional[str]:
    for n in names:
        if n in df.columns:
            return n
    return None

# ----------------------------- Carga de datos -----------------------------
def load_tables(data_dir: str) -> dict:
    paths = {k: os.path.join(data_dir, v) for k, v in FILES.items()}
    for k, p in paths.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"Falta el archivo requerido: {p}")
    claims = _read_csv_smart(paths["claims"])
    unsuccessful = _read_csv_smart(paths["unsuccessful"])
    fraud_id = _read_csv_smart(paths["fraud_id"])
    payments = _read_csv_smart(paths["payments"])
    return {"claims": claims, "unsuccessful": unsuccessful, "fraud_id": fraud_id, "payments": payments}

# ----------------------------- Normalización y fechas -----------------------------
def normalize_and_dates(t: dict) -> dict:
    # claims
    claims = t["claims"].copy()
    # columnas mínimas
    req_claims = ["claim_id", "report_date"]
    for rc in req_claims:
        if rc not in claims.columns:
            # intenta variantes
            alt = _coalesce_cols(claims, [rc, rc.upper(), rc.capitalize()])
            if alt is None:
                raise KeyError(f"claims: falta columna requerida '{rc}'")
            if alt != rc:
                claims = claims.rename(columns={alt: rc})
    # parsear report_date
    claims["report_date"] = _to_datetime_safe(claims["report_date"])
    if claims["report_date"].isna().any():
        raise ValueError("claims.report_date contiene fechas no parseables. Revisa el formato.")
    # opcional: customer_id
    cust_col = _coalesce_cols(claims, ["customer_id","client_id","policyholder_id","customerId"])
    if cust_col and cust_col != "customer_id":
        claims = claims.rename(columns={cust_col: "customer_id"})
    # opcional: amount de la reclamación
    amt_col = _coalesce_cols(claims, ["amount","claim_amount","monto","importe"])
    if amt_col and amt_col != "amount":
        claims = claims.rename(columns={amt_col: "amount"})
    if "amount" not in claims.columns:
        claims["amount"] = np.nan

    # unsuccessful
    unsuccessful = t["unsuccessful"].copy()
    u_date = MANUAL_COL_DATES["unsuccessful"] or _find_date_col(unsuccessful)
    if u_date is None:
        raise KeyError("unsuccessful_claims: no se pudo detectar columna de fecha. Configura MANUAL_COL_DATES.")
    unsuccessful[u_date] = _to_datetime_safe(unsuccessful[u_date])
    if "reason" not in unsuccessful.columns:
        # intenta razon
        rz = _coalesce_cols(unsuccessful, ["reason","motivo","cause"])
        if rz:
            unsuccessful = unsuccessful.rename(columns={rz:"reason"})
        else:
            unsuccessful["reason"] = np.nan

    # fraud identification
    fraud_id = t["fraud_id"].copy()
    f_date = MANUAL_COL_DATES["fraud_id"] or _find_date_col(fraud_id)
    if f_date is None:
        raise KeyError("fraud_identification: no se pudo detectar columna de fecha. Configura MANUAL_COL_DATES.")
    fraud_id[f_date] = _to_datetime_safe(fraud_id[f_date])
    if "status" not in fraud_id.columns:
        st = _coalesce_cols(fraud_id, ["status","estado"])
        if st:
            fraud_id = fraud_id.rename(columns={st:"status"})
        else:
            fraud_id["status"] = np.nan

    # payments
    payments = t["payments"].copy()
    p_date = MANUAL_COL_DATES["payments"] or _find_date_col(payments)
    if p_date is None:
        raise KeyError("payments: no se pudo detectar columna de fecha. Configura MANUAL_COL_DATES.")
    payments[p_date] = _to_datetime_safe(payments[p_date])
    if "payment_type" not in payments.columns:
        pt = _coalesce_cols(payments, ["payment_type","tipo_pago","tipo"])
        if pt:
            payments = payments.rename(columns={pt:"payment_type"})
        else:
            payments["payment_type"] = np.nan
    if "recovery_reason" not in payments.columns:
        rr = _coalesce_cols(payments, ["recovery_reason","motivo_recupero","reason"])
        if rr:
            payments = payments.rename(columns={rr:"recovery_reason"})
        else:
            payments["recovery_reason"] = np.nan
    if "amount" not in payments.columns:
        am = _coalesce_cols(payments, ["amount","monto","importe","payment_amount"])
        if am and am != "amount":
            payments = payments.rename(columns={am:"amount"})
        else:
            payments["amount"] = np.nan

    # Reunir metadatos de fechas
    meta = {"u_date": u_date, "f_date": f_date, "p_date": p_date}

    return {"claims": claims, "unsuccessful": unsuccessful, "fraud_id": fraud_id, "payments": payments, "meta": meta}

# ----------------------------- Target -----------------------------
def build_target(tbls: dict, result_days: int) -> pd.DataFrame:
    claims = tbls["claims"][["claim_id","report_date"]].copy()
    uns = tbls["unsuccessful"].copy()
    frd = tbls["fraud_id"].copy()
    pay = tbls["payments"].copy()
    u_date, f_date, p_date = tbls["meta"]["u_date"], tbls["meta"]["f_date"], tbls["meta"]["p_date"]

    # Ventanas de resultado por claim
    claims["t0"] = claims["report_date"]
    claims["t1"] = claims["report_date"] + pd.to_timedelta(result_days, unit="D")

    # Condiciones
    # a) unsuccessful.reason == 'SuspectedFraud' en (t0, t1]
    uns_merge = uns.merge(claims[["claim_id","t0","t1"]], on="claim_id", how="inner")
    cond_uns = (uns_merge["reason"].astype(str).str.lower() == "suspectedfraud".lower()) & \
               (uns_merge[u_date] > uns_merge["t0"]) & (uns_merge[u_date] <= uns_merge["t1"])
    uns_flag = uns_merge[cond_uns].groupby("claim_id").size().rename("flag_uns_sf")

    # b) fraud_id.status == 'ConfirmedFraud' en (t0, t1]
    frd_merge = frd.merge(claims[["claim_id","t0","t1"]], on="claim_id", how="inner")
    cond_frd = (frd_merge["status"].astype(str).str.lower() == "confirmedfraud".lower()) & \
               (frd_merge[f_date] > frd_merge["t0"]) & (frd_merge[f_date] <= frd_merge["t1"])
    frd_flag = frd_merge[cond_frd].groupby("claim_id").size().rename("flag_frd_cf")

    # c) payments.type == 'Recovery' & recovery_reason == 'Fraud' en (t0, t1]
    pay_merge = pay.merge(claims[["claim_id","t0","t1"]], on="claim_id", how="inner")
    cond_pay = (pay_merge["payment_type"].astype(str).str.lower() == "recovery".lower()) & \
               (pay_merge["recovery_reason"].astype(str).str.lower() == "fraud".lower()) & \
               (pay_merge[p_date] > pay_merge["t0"]) & (pay_merge[p_date] <= pay_merge["t1"])
    pay_flag = pay_merge[cond_pay].groupby("claim_id").size().rename("flag_pay_rec_fraud")

    y = claims[["claim_id","t0","t1"]].set_index("claim_id")
    y = y.join([uns_flag, frd_flag, pay_flag], how="left").fillna(0)
    y["target_fraud_90d"] = ((y["flag_uns_sf"]>0) | (y["flag_frd_cf"]>0) | (y["flag_pay_rec_fraud"]>0)).astype(int)
    return y.reset_index()

# ----------------------------- Features (sin leakage) -----------------------------
def build_features(tbls: dict, obs_days: int) -> pd.DataFrame:
    claims = tbls["claims"].copy()
    pay = tbls["payments"].copy()
    uns = tbls["unsuccessful"].copy()
    u_date, f_date, p_date = tbls["meta"]["u_date"], tbls["meta"]["f_date"], tbls["p_date"]

    # asegurar columnas mínimas
    if "customer_id" not in claims.columns:
        # features a nivel claim si no hay customer
        claims["customer_id"] = claims["claim_id"]

    # Ventana de observación [t0 - obs_days, t0)
    claims_feat = claims[["claim_id","customer_id","report_date","amount"]].copy()
    claims_feat = claims_feat.rename(columns={"report_date":"t0"})

    # Historial de claims previos por cliente
    # self-join sobre claims para contar eventos previos estrictamente antes de t0
    c2 = claims[["customer_id","claim_id","report_date","amount"]].rename(columns={"report_date":"event_date","amount":"claim_amount"})
    merged = claims_feat.merge(c2, on="customer_id", how="left", suffixes=("","_hist"))
    merged["in_win"] = (merged["event_date"] < merged["t0"]) & (merged["event_date"] >= (merged["t0"] - pd.to_timedelta(obs_days, unit="D")))

    grp = merged[merged["in_win"]].groupby("claim_id")
    f_claims_n = grp["claim_id_hist"].nunique().rename("n_prev_claims_obs")
    f_claims_sum = grp["claim_amount"].sum().rename("sum_prev_claim_amount_obs")

    # Pagos previos por claim del cliente
    pay_cust = pay.merge(claims_feat[["claim_id","customer_id","t0"]], on="claim_id", how="right")
    # Si hay pagos de otros claims del mismo cliente (no sabemos), opción: unir por customer si existiera 'customer_id' en payments.
    # Por simplicidad, usamos 'claim_id' actual.
    pay_cust["in_win"] = (pay_cust[p_date] < pay_cust["t0"]) & (pay_cust[p_date] >= (pay_cust["t0"] - pd.to_timedelta(obs_days, unit="D")))
    grp_pay = pay_cust[pay_cust["in_win"]].groupby("claim_id")
    f_pay_n = grp_pay.size().rename("n_prev_payments_obs")
    f_pay_sum = grp_pay["amount"].sum(min_count=1).rename("sum_prev_payments_obs")
    f_pay_rec = (pay_cust[pay_cust["in_win"]]
                 .assign(rec=lambda d: ((d["payment_type"].astype(str).str.lower()=="recovery") &
                                        (d["recovery_reason"].astype(str).str.lower()=="fraud")).astype(int))
                 .groupby("claim_id")["rec"].sum().rename("n_prev_recoveries_obs"))

    # Unsuccessful previos (banderas)
    unsj = uns.merge(claims_feat[["claim_id","t0"]], on="claim_id", how="right")
    unsj["in_win"] = (unsj[u_date] < unsj["t0"]) & (unsj[u_date] >= (unsj["t0"] - pd.to_timedelta(obs_days, unit="D")))
    f_uns_sf = (unsj[unsj["in_win"]]
                .assign(sf=lambda d: (d["reason"].astype(str).str.lower()=="suspectedfraud".lower()).astype(int))
                .groupby("claim_id")["sf"].sum().rename("n_prev_unsuspectedfraud_obs"))

    features = claims_feat.set_index("claim_id").join([
        f_claims_n, f_claims_sum, f_pay_n, f_pay_sum, f_pay_rec, f_uns_sf
    ], how="left").fillna(0)

    # Ratios y densidades
    # Evitar div 0
    features["avg_prev_claim_amount_obs"] = np.where(features["n_prev_claims_obs"]>0,
                                                     features["sum_prev_claim_amount_obs"]/features["n_prev_claims_obs"], 0)
    features["pay_to_claim_ratio_obs"] = np.where(features["sum_prev_claim_amount_obs"]>0,
                                                  features["sum_prev_payments_obs"]/features["sum_prev_claim_amount_obs"], 0)
    # Feature base: monto de la reclamación actual (si existe)
    features["claim_amount_t0"] = features["amount"].fillna(0)
    features = features.drop(columns=["amount"])

    return features.reset_index()

# ----------------------------- Auditoría de leakage -----------------------------
def audit_leakage(tbls: dict, y: pd.DataFrame, obs_days: int, result_days: int) -> str:
    # Chequeos simples: contar eventos fuera de ventanas, etc.
    claims = tbls["claims"].copy()
    pay = tbls["payments"].copy()
    uns = tbls["unsuccessful"].copy()
    frd = tbls["fraud_id"].copy()
    u_date, f_date, p_date = tbls["meta"]["u_date"], tbls["meta"]["f_date"], tbls["p_date"]

    base = claims[["claim_id","report_date"]].rename(columns={"report_date":"t0"})
    base["obs_start"] = base["t0"] - pd.to_timedelta(obs_days, unit="D")
    base["t1"] = base["t0"] + pd.to_timedelta(result_days, unit="D")

    # payments fuera de observación pero usados como features? (no deberían)
    pj = pay.merge(base, on="claim_id", how="inner")
    used_as_feat = (pj[p_date] < pj["t0"]) & (pj[p_date] >= pj["obs_start"])
    after_t0 = (pj[p_date] >= pj["t0"])
    cnt_feat = int(used_as_feat.sum())
    cnt_after = int(after_t0.sum())

    # unsuccessful en resultado vs fuera
    uj = uns.merge(base, on="claim_id", how="inner")
    in_res = (uj[u_date] > uj["t0"]) & (uj[u_date] <= uj["t1"])
    before_t0 = (uj[u_date] <= uj["t0"])
    cnt_uns_res = int(in_res.sum())
    cnt_uns_before = int(before_t0.sum())

    # fraud_id en resultado
    fj = frd.merge(base, on="claim_id", how="inner")
    in_res_f = (fj[f_date] > fj["t0"]) & (fj[f_date] <= fj["t1"])
    cnt_frd_res = int(in_res_f.sum())

    report = [
        f"Auditoría de leakage",
        f"Total claims: {len(base)}",
        f"OBS_DAYS={obs_days}, RESULT_DAYS={result_days}",
        "",
        f"Payments como features (dentro de observación): {cnt_feat} registros.",
        f"Payments después de t0 (NO utilizados como features): {cnt_after} registros.",
        "",
        f"Unsuccessful en ventana de resultado (para target): {cnt_uns_res} registros.",
        f"Unsuccessful en/antes de t0 (pueden aportar features, NO target): {cnt_uns_before} registros.",
        "",
        f"Fraud_identification en ventana de resultado (para target): {cnt_frd_res} registros.",
    ]
    return "\n".join(report)

# ----------------------------- Diccionario de datos -----------------------------
def build_dictionary(abt: pd.DataFrame) -> pd.DataFrame:
    desc = {
        "claim_id": "Identificador único de la reclamación (sujeto de predicción)",
        "t0": "Fecha de reporte del claim (corte de features)",
        "n_prev_claims_obs": f"Número de reclamos previos del cliente en {OBS_DAYS} días antes de t0",
        "sum_prev_claim_amount_obs": f"Suma de montos reclamados previos en ventana de {OBS_DAYS} días",
        "n_prev_payments_obs": f"Número de pagos registrados en ventana de {OBS_DAYS} días antes de t0",
        "sum_prev_payments_obs": f"Total pagado en ventana de {OBS_DAYS} días antes de t0",
        "n_prev_recoveries_obs": f"Número de pagos de tipo Recovery-Fraud en ventana de {OBS_DAYS} días",
        "n_prev_unsuspectedfraud_obs": f"Cantidad de 'SuspectedFraud' previos en ventana de observación",
        "avg_prev_claim_amount_obs": "Promedio de monto por reclamo previo en la ventana de observación",
        "pay_to_claim_ratio_obs": "Ratio pagos/claims en ventana de observación",
        "claim_amount_t0": "Monto de la reclamación actual (si disponible)",
        "target_fraud_90d": f"Target de fraude en {RESULT_DAYS} días (1 si se cumple alguna condición)"
    }
    rows = []
    for c in abt.columns:
        rows.append({
            "variable": c,
            "tipo": str(abt[c].dtype),
            "descripcion": desc.get(c, "")
        })
    return pd.DataFrame(rows)

# ----------------------------- Main -----------------------------
def main():
    out_dir = os.environ.get("TP_OUT_DIR", ".")
    os.makedirs(out_dir, exist_ok=True)

    tbls_raw = load_tables(DATA_DIR)
    tbls = normalize_and_dates(tbls_raw)

    y = build_target(tbls, RESULT_DAYS)
    X = build_features(tbls, OBS_DAYS)

    abt = X.merge(y[["claim_id","target_fraud_90d"]], on="claim_id", how="left")
    # Orden amigable
    front = ["claim_id","t0","claim_amount_t0","n_prev_claims_obs","sum_prev_claim_amount_obs",
             "n_prev_payments_obs","sum_prev_payments_obs","n_prev_recoveries_obs",
             "n_prev_unsuspectedfraud_obs","avg_prev_claim_amount_obs","pay_to_claim_ratio_obs",
             "target_fraud_90d"]
    cols = [c for c in front if c in abt.columns] + [c for c in abt.columns if c not in front]
    abt = abt[cols]

    # Auditoría
    audit = audit_leakage(tbls, y, OBS_DAYS, RESULT_DAYS)

    # Salidas
    abt_path = os.path.join(out_dir, "abt_fraude.csv")
    dict_path = os.path.join(out_dir, "diccionario_abt.csv")
    audit_path = os.path.join(out_dir, "auditoria_leakage.txt")

    abt.to_csv(abt_path, index=False, encoding="utf-8")
    build_dictionary(abt).to_csv(dict_path, index=False, encoding="utf-8")
    with open(audit_path, "w", encoding="utf-8") as f:
        f.write(audit)

    print("Listo.")
    print(f"ABT: {abt_path}")
    print(f"Diccionario: {dict_path}")
    print(f"Auditoría: {audit_path}")
    print(f"Filas ABT: {len(abt):,}")

if __name__ == "__main__":
    main()
