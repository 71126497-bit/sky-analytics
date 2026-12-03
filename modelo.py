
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
        ), ["ruta"])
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

