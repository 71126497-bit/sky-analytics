
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from database import conectar_supabase

BASE = Path(__file__).resolve().parent

supabase = conectar_supabase()
modelo = joblib.load(BASE / "modelo_sky.pkl")

demanda = pd.DataFrame(
    supabase.table("fact_demanda")
    .select("*").order("id_demanda").execute().data
)

rutas = pd.DataFrame(
    supabase.table("dim_ruta").select("*").execute().data
)

tiempo = pd.DataFrame(
    supabase.table("dim_tiempo").select("*").execute().data
)

df = demanda.merge(rutas, on="id_ruta")
df = df.merge(tiempo, on="id_tiempo")

df["fecha"] = pd.to_datetime(df["fecha"])
df = df.sort_values(["ruta", "fecha"])

# Predicciones de prueba

prueba = pd.read_csv(
    BASE / "predicciones.csv",
    parse_dates=["fecha"]
)

prueba = prueba.rename(columns={
    "pasajeros_predichos": "prediccion"
})

prueba["anio"] = prueba["fecha"].dt.year
prueba["mes"] = prueba["fecha"].dt.month

prueba["error"] = (
    prueba["pasajeros_reales"] - prueba["prediccion"]
)

prueba["error_abs_pct"] = (
    prueba["error"].abs()
    / prueba["pasajeros_reales"].replace(0, np.nan)
) * 100

prueba["tipo"] = "Prueba"
prueba["limite_inferior"] = np.nan
prueba["limite_superior"] = np.nan

# Margen orientativo basado en RMSE

rmse = np.sqrt((prueba["error"] ** 2).mean())
margen = 1.96 * rmse

# Pronosticos futuros

pronosticos = []

for ruta, datos in df.groupby("ruta"):

    datos = datos.sort_values("fecha")

    historial = datos["pasajeros_reales"].tolist()

    ultima_fecha = datos["fecha"].max()

    for i in range(1, 4):

        fecha = ultima_fecha + pd.DateOffset(months=i)

        entrada = pd.DataFrame([{
            "ruta": ruta,
            "mes": fecha.month,
            "rezago_1": historial[-1],
            "rezago_2": historial[-2],
            "rezago_3": historial[-3],
            "promedio_3": np.mean(historial[-3:])
        }])

        prediccion = max(
            0, float(modelo.predict(entrada)[0])
        )

        historial.append(prediccion)

        pronosticos.append({
            "fecha": fecha,
            "ruta": ruta,
            "anio": fecha.year,
            "mes": fecha.month,
            "pasajeros_reales": np.nan,
            "prediccion": round(prediccion),
            "error": np.nan,
            "error_abs_pct": np.nan,
            "tipo": "Pronóstico",
            "limite_inferior": max(
                0, round(prediccion - margen)
            ),
            "limite_superior": round(
                prediccion + margen
            )
        })

futuro = pd.DataFrame(pronosticos)

# Tabla completa de predicciones

columnas = [
    "fecha", "ruta", "anio", "mes",
    "pasajeros_reales", "prediccion",
    "error", "error_abs_pct", "tipo",
    "limite_inferior", "limite_superior"
]

completo = pd.concat(
    [prueba, futuro],
    ignore_index=True
)[columnas]

completo.to_csv(
    BASE / "powerbi_predicciones.csv",
    index=False,
    encoding="utf-8-sig"
)

# Tabla de pronosticos

tabla_futuro = futuro[[
    "ruta", "fecha", "prediccion",
    "limite_inferior", "limite_superior"
]].rename(columns={
    "prediccion": "pasajeros_pronosticados"
})

tabla_futuro.to_csv(
    BASE / "powerbi_pronosticos.csv",
    index=False,
    encoding="utf-8-sig"
)

# Error por ruta

errores = []

for ruta, datos in prueba.groupby("ruta"):

    errores.append({
        "ruta": ruta,
        "MAE": datos["error"].abs().mean(),
        "RMSE": np.sqrt(
            (datos["error"] ** 2).mean()
        ),
        "MAPE": datos["error_abs_pct"].mean()
    })

pd.DataFrame(errores).to_csv(
    BASE / "powerbi_error_ruta.csv",
    index=False,
    encoding="utf-8-sig"
)

print("===================================")
print("EXPORTACION POWER BI COMPLETADA")
print("Predicciones de prueba:", len(prueba))
print("Pronosticos futuros:", len(futuro))
print("Total de registros:", len(completo))
print("Rutas analizadas:", len(errores))
print("===================================")
