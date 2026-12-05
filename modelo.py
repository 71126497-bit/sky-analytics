
import pandas as pd
import numpy as np
import joblib

from database import conectar_supabase
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

# 1. Conexion con Supabase
supabase = conectar_supabase()

# 2. Obtener datos del Data Warehouse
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

# 3. Unir las tablas
df = demanda.merge(rutas, on="id_ruta")
df = df.merge(tiempo, on="id_tiempo")

df["fecha"] = pd.to_datetime(df["fecha"])
df = df.sort_values(["ruta", "fecha"])

# 4. Crear variables predictivas
grupo = df.groupby("ruta")["pasajeros_reales"]

df["rezago_1"] = grupo.shift(1)
df["rezago_2"] = grupo.shift(2)
df["rezago_3"] = grupo.shift(3)

df["promedio_3"] = df[
    ["rezago_1", "rezago_2", "rezago_3"]
].mean(axis=1)

df = df.dropna(subset=[
    "rezago_1", "rezago_2", "rezago_3"
])

# 5. Separar entrenamiento y prueba
entrenamiento = df[df["fecha"] < "2024-12-01"]
prueba = df[df["fecha"] >= "2024-12-01"]

variables = [
    "ruta", "mes", "rezago_1",
    "rezago_2", "rezago_3", "promedio_3"
]

X_train = entrenamiento[variables]
y_train = entrenamiento["pasajeros_reales"]

X_test = prueba[variables]
y_test = prueba["pasajeros_reales"]

# 6. Preparar variables
preprocesamiento = ColumnTransformer(
    [
        ("ruta", OneHotEncoder(
            handle_unknown="ignore"
       ), ["ruta", "mes"])
    ],
    remainder="passthrough"
)

# 7. Crear y entrenar el modelo
modelo = Pipeline([
    ("preprocesamiento", preprocesamiento),
    ("regresion", LinearRegression())
])

modelo.fit(X_train, y_train)

# 8. Generar predicciones
predicciones = modelo.predict(X_test)
predicciones = np.maximum(predicciones, 0)
# Validacion cruzada temporal

from sklearn.model_selection import TimeSeriesSplit
from sklearn.base import clone

fechas = sorted(entrenamiento["fecha"].unique())

tscv = TimeSeriesSplit(n_splits=5)

resultados_cv = []

for numero, (idx_train, idx_val) in enumerate(
    tscv.split(fechas), start=1
):

    fechas_train = [fechas[i] for i in idx_train]
    fechas_val = [fechas[i] for i in idx_val]

    datos_train = entrenamiento[
        entrenamiento["fecha"].isin(fechas_train)
    ]

    datos_val = entrenamiento[
        entrenamiento["fecha"].isin(fechas_val)
    ]

    modelo_cv = clone(modelo)

    modelo_cv.fit(
        datos_train[variables],
        datos_train["pasajeros_reales"]
    )

    pred_cv = modelo_cv.predict(
        datos_val[variables]
    )

    pred_cv = np.maximum(pred_cv, 0)

    real_cv = datos_val["pasajeros_reales"]

    resultados_cv.append({
        "Division": numero,
        "Inicio_entrenamiento": min(fechas_train),
        "Fin_entrenamiento": max(fechas_train),
        "Inicio_validacion": min(fechas_val),
        "Fin_validacion": max(fechas_val),
        "Entrenamiento": len(datos_train),
        "Validacion": len(datos_val),
        "R2": r2_score(real_cv, pred_cv),
        "MAE": mean_absolute_error(real_cv, pred_cv),
        "RMSE": np.sqrt(
            mean_squared_error(real_cv, pred_cv)
        ),
        "MAPE": mean_absolute_percentage_error(
            real_cv, pred_cv
        ) * 100
    })

validacion = pd.DataFrame(resultados_cv)

validacion.to_csv(
    "validacion_temporal.csv",
    index=False
)

print("\nVALIDACION TEMPORAL")
print(validacion.round(4).to_string(index=False))

print("\nPROMEDIO DE VALIDACION")
print(
    validacion[["R2", "MAE", "RMSE", "MAPE"]]
    .mean().round(4)
)

# Comparacion de modelos predictivos

base_1 = X_test["rezago_1"].to_numpy()
base_2 = X_test["promedio_3"].to_numpy()

columnas_a = ["rezago_1", "rezago_2", "rezago_3"]

modelo_a = LinearRegression()
modelo_a.fit(X_train[columnas_a], y_train)

pred_a = modelo_a.predict(X_test[columnas_a])
pred_a = np.maximum(pred_a, 0)

alternativas = {
    "Base 1 - Mes anterior": base_1,
    "Base 2 - Promedio 3 meses": base_2,
    "Modelo A - Regresion con rezagos": pred_a,
    "Modelo B - Regresion completa": predicciones
}

resultados = []

for nombre, pred in alternativas.items():
    resultados.append({
        "Modelo": nombre,
        "R2": r2_score(y_test, pred),
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "MAPE": mean_absolute_percentage_error(y_test, pred) * 100
    })

comparacion = pd.DataFrame(resultados)

comparacion.to_csv(
    "comparacion_modelos.csv",
    index=False
)

print("\nCOMPARACION DE MODELOS")
print(comparacion.round(4).to_string(index=False))


# 9. Evaluar el modelo
r2 = r2_score(y_test, predicciones)
mae = mean_absolute_error(y_test, predicciones)
rmse = np.sqrt(
    mean_squared_error(y_test, predicciones)
)
mape = mean_absolute_percentage_error(
    y_test, predicciones
) * 100

# 10. Guardar el modelo
joblib.dump(modelo, "modelo_sky.pkl")

# 11. Guardar resultados
resultados = prueba[
    ["fecha", "ruta", "pasajeros_reales"]
].copy()

resultados["pasajeros_predichos"] = (
    predicciones.round().astype(int)
)

resultados.to_csv(
    "predicciones.csv", index=False
)

# 12. Mostrar resultados
print("================================")
print("SKY ANALYTICS - MACHINE LEARNING")
print("================================")
print("Registros originales:", len(demanda))
print("Entrenamiento:", len(entrenamiento))
print("Prueba:", len(prueba))
print(f"R2: {r2:.4f}")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"MAPE: {mape:.2f}%")
print("Modelo guardado correctamente")
print("================================")

