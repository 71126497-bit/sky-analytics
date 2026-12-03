
import pandas as pd
from pathlib import Path

df = pd.read_csv("predicciones.csv")

valores = []

for _, fila in df.iterrows():

    fecha = pd.Timestamp(
        fila["fecha"]
    ).strftime("%Y-%m-%d")

    ruta = str(fila["ruta"]).replace("'", "''")

    prediccion = int(fila["pasajeros_predichos"])

    valores.append(
        f"('{fecha}', '{ruta}', {prediccion})"
    )

datos = ",\n".join(valores)

sql = f"""
WITH datos (fecha, ruta, pasajeros) AS (
    VALUES
    {datos}
)
INSERT INTO public.fact_prediccion (
    id_ruta,
    id_tiempo,
    id_modelo,
    pasajeros_predichos
)
SELECT
    r.id_ruta,
    t.id_tiempo,
    m.id_modelo,
    d.pasajeros
FROM datos d
JOIN public.dim_ruta r
    ON r.ruta = d.ruta
JOIN public.dim_tiempo t
    ON t.fecha = d.fecha::date
JOIN public.dim_modelo m
    ON m.nombre = 'Regresion lineal'
    AND m.version = '1.0'
ON CONFLICT (id_ruta, id_tiempo, id_modelo)
DO UPDATE SET
    pasajeros_predichos =
        EXCLUDED.pasajeros_predichos;

SELECT COUNT(*) AS total_predicciones
FROM public.fact_prediccion;
"""

Path("cargar_predicciones.sql").write_text(
    sql,
    encoding="utf-8"
)

print("================================")
print("SKY ANALYTICS - DATA WAREHOUSE")
print("Predicciones exportadas:", len(df))
print("Archivo SQL generado correctamente")
print("================================")

