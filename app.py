
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

from database import conectar_supabase
from pathlib import Path
from auth import mostrar_autenticacion, usuario_autenticado, cerrar_sesion
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

# Calcular métricas automáticamente
archivo = Path(__file__).parent / "predicciones.csv"
df_evaluacion = pd.read_csv(archivo)

y_real = df_evaluacion["pasajeros_reales"]
y_pred = df_evaluacion["pasajeros_predichos"]

r2_modelo = r2_score(y_real, y_pred)
mae_modelo = mean_absolute_error(y_real, y_pred)
rmse_modelo = mean_squared_error(y_real, y_pred) ** 0.5
mape_modelo = mean_absolute_percentage_error(y_real, y_pred) * 100


st.set_page_config(
    page_title="SKY Analytics",
    page_icon="✈️",
    layout="wide"
)

# DISEÑO PROFESIONAL
st.markdown("""
<style>
.stApp {
    background: linear-gradient(
        135deg, #100b29, #211442, #102c40
    );
    color: white;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #30165e, #160e30
    );
}

[data-testid="stMetric"] {
    background: linear-gradient(
        135deg, #39236c, #164b59
    );
    padding: 22px;
    border-radius: 18px;
    border: 1px solid #8064bd;
    box-shadow: 0 8px 25px #00000030;
}

[data-testid="stMetricValue"] {
    color: #39efd0 !important;
    font-weight: bold;
}

h1, h2, h3, p, label {
    color: white !important;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(
        90deg, #7839df, #008577
    );
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: bold;
}

.hero {
    min-height: 340px;
    padding: 40px;
    border-radius: 24px;
    background-image:
        linear-gradient(
            90deg,
            rgba(20,10,45,0.95),
            rgba(20,10,45,0.25)
        ),
        url('https://images.unsplash.com/photo-1436491865332-7a61a109cc05?w=1600&q=85');
    background-size: cover;
    background-position: center;
    margin-bottom: 25px;
    border: 1px solid #8064bd;
}

.hero h1 {
    font-size: clamp(32px, 5vw, 55px);
}

.hero p {
    font-size: 18px;
    max-width: 550px;
}

.hero-tag {
    color: #39efd0;
    font-weight: bold;
    letter-spacing: 3px;
}

</style>
""", unsafe_allow_html=True)
# CONTROL DE ACCESO
if not usuario_autenticado():
    mostrar_autenticacion()
    st.stop()
# CARGAR DATOS DESDE SUPABASE
@st.cache_data(ttl=300)
def cargar_datos():

    supabase = conectar_supabase()

    demanda = pd.DataFrame(
        supabase.table("fact_demanda")
        .select("*").order("id_demanda")
        .execute().data
    )

    rutas = pd.DataFrame(
        supabase.table("dim_ruta")
        .select("*").execute().data
    )

    tiempo = pd.DataFrame(
        supabase.table("dim_tiempo")
        .select("*").execute().data
    )

    df = demanda.merge(rutas, on="id_ruta")
    df = df.merge(tiempo, on="id_tiempo")

    df["fecha"] = pd.to_datetime(df["fecha"])

    return df.sort_values(["ruta", "fecha"])


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_sky.pkl")


df = cargar_datos()
modelo = cargar_modelo()

resultados = pd.read_csv(
    "predicciones.csv",
    parse_dates=["fecha"]
)

# COLORES DE LOS GRAFICOS
colores = [
    "#39efd0",
    "#a855f7",
    "#38bdf8",
    "#f472b6",
    "#fbbf24",
    "#818cf8",
    "#34d399",
    "#fb7185",
    "#22d3ee",
    "#c084fc"
]

def mostrar_grafico(fig):

    fig.update_layout(
        paper_bgcolor="#211442",
        plot_bgcolor="#211442",
        font_color="white",
        margin=dict(l=30, r=30, t=60, b=30)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# MENU LATERAL
st.sidebar.image("logo.png", width=180)
st.sidebar.title("✈️ SKY Analytics")
st.sidebar.caption("AVIATION INTELLIGENCE")
# PERFIL DEL USUARIO
usuario = st.session_state["usuario"]

st.sidebar.write(
    f"👤 Bienvenido, {usuario['nombre']}"
)

st.sidebar.caption(usuario["correo"])

if st.sidebar.button("🔒 Cerrar sesión"):
    cerrar_sesion()
st.sidebar.divider()

menu = st.sidebar.radio(
    "MENÚ PRINCIPAL",
    [
        "🏠 Inicio",
        "📊 Dashboard",
        "📈 Power BI Interactivo",
        "🤖 Predicción de demanda",
        "📈 Rendimiento del modelo",
        "🗄️ Data Warehouse",
        "💬 Chatbot"
    ]
)

st.sidebar.divider()

st.sidebar.success("Base de datos conectada")

st.sidebar.link_button(
    "💬 Abrir chatbot de Telegram",
    "https://t.me/SkyAnalyticsUC_bot"
)

st.sidebar.info("Machine Learning activo")
st.sidebar.caption(
    "Universidad Continental"
)
st.sidebar.caption(
    "Proyecto académico independiente"
)

# INICIO
if menu == "🏠 Inicio":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">
            AVIATION INTELLIGENCE
        </div>
        <h1>✈ SKY Analytics</h1>
        <p>
            Inteligencia artificial para anticipar
            la demanda de pasajeros y mejorar
            la planificación aérea.
        </p>
        <p>
            Machine Learning | Data Warehouse |
            Business Intelligence
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "✈ Rutas aéreas",
        df["ruta"].nunique()
    )

    c2.metric(
        "🗄 Registros",
        f"{len(df):,}"
    )

    c3.metric(
        "📈 R² del modelo",
        f"{r2_modelo * 100:.2f}%"
    )

    c4.metric(
        "🎯 Error MAPE",
        f"{mape_modelo:.2f}%"
    )

    st.divider()

    st.subheader("🌎 Inteligencia para la aviación")

    a, b, c = st.columns(3)

    with a:
        st.image(
            "https://images.unsplash.com/photo-1569154941061-e231b4725ef1?w=800&q=80",
            use_container_width=True
        )
        st.subheader("Planificación aérea")
        st.write(
            "Análisis de la demanda para mejorar "
            "la planificación de vuelos."
        )

    with b:
        st.image(
            "https://images.unsplash.com/photo-1436491865332-7a61a109cc05?w=800&q=80",
            use_container_width=True
        )
        st.subheader("Predicción inteligente")
        st.write(
            "Estimación de pasajeros mediante "
            "Machine Learning."
        )

    with c:
        st.image(
            "https://images.unsplash.com/photo-1540339832862-474599807836?w=800&q=80",
            use_container_width=True
        )
        st.subheader("Análisis de rutas")
        st.write(
            "Identificación de tendencias y "
            "oportunidades comerciales."
        )

    st.divider()

    st.subheader("📊 Demanda histórica por ruta")

    resumen = df.groupby(
        "ruta",
        as_index=False
    )["pasajeros_reales"].sum()

    fig = px.bar(
        resumen,
        x="ruta",
        y="pasajeros_reales",
        color="ruta",
        color_discrete_sequence=colores,
        template="plotly_dark",
        labels={
            "ruta": "Ruta aérea",
            "pasajeros_reales": "Pasajeros"
        }
    )

    mostrar_grafico(fig)

    st.subheader("🎯 Problema de negocio")

    st.write("""
    La dificultad para anticipar la demanda de
    pasajeros puede generar problemas en la
    planificación de vuelos, asignación de
    recursos y decisiones comerciales.
    """)

    st.subheader("💡 Solución propuesta")

    st.write("""
    SKY Analytics integra una base de datos
    en la nube, análisis de información y
    Machine Learning para pronosticar la
    demanda mensual de pasajeros.
    """)


# POWER BI INTERACTIVO
elif menu == "📈 Power BI Interactivo":

    st.title("📊 Power BI Interactivo")

    st.write(
        "Explora la demanda histórica, los indicadores "
        "y los pronósticos de pasajeros por ruta aérea."
    )

    powerbi_url = "https://app.powerbi.com/view?r=eyJrIjoiMzkwYTJlYWYtMjY2NS00OTNkLThkMWYtNThkNmQxODcwOGIzIiwidCI6Ijk2NjIzM2UzLTBiNzUtNGM3Ny04NzdhLWQ5YjcwYTY5ZWEwMSIsImMiOjR9"

    st.components.v1.iframe(
        powerbi_url,
        height=750,
        scrolling=True
    )

    st.link_button(
        "🌐 Abrir Power BI en pantalla completa",
        powerbi_url
    )

    st.caption(
        "Fuente: SKY Analytics | Datos simulados con fines académicos."
    )



# DASHBOARD
elif menu == "📊 Dashboard":

    st.title("📊 Dashboard de demanda aérea")

    st.write(
        "Explora los indicadores históricos "
        "de cada ruta aérea."
    )

    ruta = st.selectbox(
        "✈ Selecciona una ruta",
        sorted(df["ruta"].unique())
    )

    datos = df[df["ruta"] == ruta]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total de pasajeros",
        f'{datos["pasajeros_reales"].sum():,}'
    )

    c2.metric(
        "Promedio mensual",
        f'{datos["pasajeros_reales"].mean():,.0f}'
    )

    c3.metric(
        "Máximo mensual",
        f'{datos["pasajeros_reales"].max():,}'
    )

    c4.metric(
        "Meses registrados",
        len(datos)
    )
    st.divider()

    st.subheader("📈 Indicadores estratégicos de demanda")

    historico_kpi = datos.copy()

    historico_kpi["fecha"] = pd.to_datetime(
        historico_kpi["fecha"]
    )

    serie_kpi = historico_kpi.groupby(
        historico_kpi["fecha"].dt.to_period("M")
    )["pasajeros_reales"].sum().sort_index()

    ultimo_mes = serie_kpi.index[-1]
    demanda_actual = serie_kpi.iloc[-1]

    demanda_anterior = serie_kpi.get(
        ultimo_mes - 1, np.nan
    )

    demanda_anual = serie_kpi.get(
        ultimo_mes - 12, np.nan
    )

    crecimiento_mensual = (
        (demanda_actual - demanda_anterior)
        / demanda_anterior * 100
        if demanda_anterior > 0 else np.nan
    )

    crecimiento_anual = (
        (demanda_actual - demanda_anual)
        / demanda_anual * 100
        if demanda_anual > 0 else np.nan
    )

    a, b = st.columns(2)

    a.metric(
        "Crecimiento mensual",
        f"{crecimiento_mensual:+.2f}%"
        if pd.notna(crecimiento_mensual)
        else "Sin datos"
    )

    b.metric(
        "Crecimiento interanual",
        f"{crecimiento_anual:+.2f}%"
        if pd.notna(crecimiento_anual)
        else "Sin datos"
    )

    c, d = st.columns(2)

    c.metric(
        "Último mes registrado",
        str(ultimo_mes)
    )

    d.metric(
        "Demanda del último mes",
        f"{demanda_actual:,.0f}"
    )

    st.subheader("Fórmulas y metas empresariales")

    tabla_kpi = pd.DataFrame({
        "Indicador": [
            "Crecimiento mensual",
            "Crecimiento interanual"
        ],
        "Formula": [
            "(Actual - Mes anterior) / Mes anterior x 100",
            "(Actual - Mismo mes año anterior) / Año anterior x 100"
        ],
        "Unidad": ["%", "%"],
        "Meta propuesta": ["> 0%", "> 0%"],
        "Resultado": [
            f"{crecimiento_mensual:.2f}%"
            if pd.notna(crecimiento_mensual)
            else "Sin datos",
            f"{crecimiento_anual:.2f}%"
            if pd.notna(crecimiento_anual)
            else "Sin datos"
        ],
        "Estado": [
            "Sin datos"
            if pd.isna(crecimiento_mensual)
            else "Cumple"
            if crecimiento_mensual > 0
            else "No cumple",
            "Sin datos"
            if pd.isna(crecimiento_anual)
            else "Cumple"
            if crecimiento_anual > 0
            else "No cumple"
        ]
    })

    st.dataframe(
        tabla_kpi,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Metas académicas propuestas. "
        "Indicadores calculados con datos históricos simulados."
    )

    st.subheader("💡 Recomendaciones empresariales")

    if pd.isna(crecimiento_mensual):
        st.info("No existen datos suficientes para comparar meses.")

    elif crecimiento_mensual > 0:
        st.success(
            f"La demanda de {ruta} aumentó "
            f"{crecimiento_mensual:.2f}% respecto al mes anterior. "
            "Se recomienda evaluar la capacidad y frecuencia de vuelos."
        )

    elif crecimiento_mensual < 0:
        st.warning(
            f"La demanda de {ruta} disminuyó "
            f"{abs(crecimiento_mensual):.2f}%. "
            "Se recomienda evaluar promociones y ocupación."
        )

    else:
        st.info(
            "La demanda se mantiene estable. "
            "Se recomienda monitorear su evolución."
        )

    st.divider()


    fig = px.area(
        datos,
        x="fecha",
        y="pasajeros_reales",
        title=f"Evolución histórica: {ruta}",
        color_discrete_sequence=["#39efd0"],
        template="plotly_dark",
        labels={
            "fecha": "Fecha",
            "pasajeros_reales": "Pasajeros"
        }
    )

    mostrar_grafico(fig)

    st.subheader(
        "Pasajeros reales vs. predichos"
    )

    comparacion = resultados[
        resultados["ruta"] == ruta
    ]
    st.subheader("🎯 Precisión del modelo por ruta")

    evaluacion_ruta = comparacion[
        ["pasajeros_reales", "pasajeros_predichos"]
    ].dropna().copy()

    if not evaluacion_ruta.empty:

        real = evaluacion_ruta["pasajeros_reales"]
        predicho = evaluacion_ruta["pasajeros_predichos"]

        error = real - predicho

        mae_ruta = np.abs(error).mean()

        rmse_ruta = np.sqrt(
            (error ** 2).mean()
        )

        validos = real != 0

        mape_ruta = (
            np.abs(
                error[validos] / real[validos]
            ).mean() * 100
        )

        a, b = st.columns(2)

        a.metric(
            "MAPE de la ruta",
            f"{mape_ruta:.2f}%"
        )

        b.metric(
            "MAE de la ruta",
            f"{mae_ruta:,.2f}"
        )

        c, d = st.columns(2)

        c.metric(
            "RMSE de la ruta",
            f"{rmse_ruta:,.2f}"
        )

        d.metric(
            "Registros evaluados",
            len(evaluacion_ruta)
        )

        tabla_precision = pd.DataFrame({
            "Indicador": ["MAPE", "MAE", "RMSE"],
            "Formula": [
                "Promedio de |Real - Predicho| / Real x 100",
                "Promedio de |Real - Predicho|",
                "Raiz del promedio del error al cuadrado"
            ],
            "Unidad": [
                "%",
                "Pasajeros",
                "Pasajeros"
            ],
            "Meta propuesta": [
                "Hasta 5%",
                "Hasta 600",
                "Hasta 800"
            ],
            "Resultado": [
                f"{mape_ruta:.2f}%",
                f"{mae_ruta:.2f}",
                f"{rmse_ruta:.2f}"
            ],
            "Estado": [
                "Sin datos" if pd.isna(mape_ruta)
                else "Cumple" if mape_ruta <= 5
                else "No cumple",
                "Cumple" if mae_ruta <= 600
                else "No cumple",
                "Cumple" if rmse_ruta <= 800
                else "No cumple"
            ]
        })

        st.dataframe(
            tabla_precision,
            hide_index=True,
            width="stretch"
        )

        if pd.isna(mape_ruta):
            st.info(
                "No existen valores suficientes "
                "para calcular el MAPE."
            )

        elif (
            mape_ruta <= 5
            and mae_ruta <= 600
            and rmse_ruta <= 800
        ):
            st.success(
                f"La ruta {ruta} cumple las metas "
                "propuestas de precision predictiva."
            )

        else:
            st.warning(
                f"La ruta {ruta} requiere revision "
                "de los indicadores que no cumplen "
                "las metas propuestas."
            )

        st.caption(
            "Metas academicas propuestas. "
            "Resultados calculados automaticamente "
            "sobre los registros disponibles."
        )

    else:
        st.info(
            "No existen predicciones disponibles "
            "para evaluar esta ruta."
        )


    fig2 = px.line(
        comparacion,
        x="fecha",
        y=[
            "pasajeros_reales",
            "pasajeros_predichos"
        ],
        markers=True,
        color_discrete_sequence=[
            "#39efd0", "#c084fc"
        ],
        template="plotly_dark"
    )

    mostrar_grafico(fig2)

    st.subheader("📋 Datos históricos")

    st.dataframe(
        datos[[
            "fecha",
            "ruta",
            "pasajeros_reales"
        ]],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Descargar reporte histórico",
        datos.to_csv(index=False),
        "reporte_historico.csv",
        "text/csv"
    )


# PREDICCIONES
elif menu == "🤖 Predicción de demanda":

    st.title("🤖 Predicción inteligente")

    st.write("""
    Selecciona una ruta aérea y genera un
    pronóstico utilizando el modelo entrenado.
    """)

    ruta = st.selectbox(
        "✈ Ruta aérea",
        sorted(df["ruta"].unique())
    )

    datos = df[
        df["ruta"] == ruta
    ].sort_values("fecha")

    ultima_fecha = datos["fecha"].max()

    cantidad_meses = st.slider(
        "Cantidad de meses a pronosticar",
        1, 12, 1
    )

    st.info(
        f"Último registro histórico: "
        f"{ultima_fecha.strftime('%m/%Y')}"
    )

    if st.button(
        "🚀 Generar predicción",
        type="primary"
    ):

        historial = datos[
            "pasajeros_reales"
        ].tolist()

        pronosticos = []

        for i in range(
            1, cantidad_meses + 1
        ):

            fecha = ultima_fecha + pd.DateOffset(
                months=i
            )

            entrada = pd.DataFrame([{
                "ruta": ruta,
                "mes": fecha.month,
                "rezago_1": historial[-1],
                "rezago_2": historial[-2],
                "rezago_3": historial[-3],
                "promedio_3": np.mean(
                    historial[-3:]
                )
            }])

            prediccion = max(
                0,
                int(round(
                    modelo.predict(entrada)[0]
                ))
            )

            historial.append(prediccion)

            pronosticos.append({
                "fecha": fecha,
                "ruta": ruta,
                "pasajeros_predichos": prediccion
            })

        st.session_state["pronostico"] = (
            pd.DataFrame(pronosticos)
        )

        st.session_state["config_pronostico"] = (
            ruta, cantidad_meses
        )

    if (
        "pronostico" in st.session_state
        and st.session_state.get(
            "config_pronostico"
        ) == (ruta, cantidad_meses)
    ):

        futuro = st.session_state["pronostico"]

        st.success(
            "Predicción generada correctamente"
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Pasajeros estimados próximo mes",
            f'{futuro.iloc[0]["pasajeros_predichos"]:,}'
        )

        c2.metric(
            "Total del periodo pronosticado",
            f'{futuro["pasajeros_predichos"].sum():,}'
        )

        fig = px.bar(
            futuro,
            x="fecha",
            y="pasajeros_predichos",
            text_auto=True,
            color_discrete_sequence=["#39efd0"],
            template="plotly_dark",
            title="Pronóstico de demanda"
        )

        mostrar_grafico(fig)

        st.dataframe(
            futuro,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "📥 Descargar predicción",
            futuro.to_csv(index=False),
            "pronostico_sky.csv",
            "text/csv"
        )
        st.divider()

        st.subheader("💡 Recomendaciones inteligentes")

        mayor = futuro.loc[
            futuro["pasajeros_predichos"].idxmax()
        ]

        menor = futuro.loc[
            futuro["pasajeros_predichos"].idxmin()
        ]

        promedio_futuro = futuro[
            "pasajeros_predichos"
        ].mean()

        mes_mayor = pd.to_datetime(
            mayor["fecha"]
        ).strftime("%m/%Y")

        mes_menor = pd.to_datetime(
            menor["fecha"]
        ).strftime("%m/%Y")

        a, b = st.columns(2)

        a.metric(
            "Mayor demanda proyectada",
            f"{mayor['pasajeros_predichos']:,.0f}"
        )

        b.metric(
            "Menor demanda proyectada",
            f"{menor['pasajeros_predichos']:,.0f}"
        )

        c, d = st.columns(2)

        c.metric(
            "Mes de mayor demanda",
            mes_mayor
        )

        d.metric(
            "Mes de menor demanda",
            mes_menor
        )

        st.metric(
            "Promedio mensual proyectado",
            f"{promedio_futuro:,.0f} pasajeros"
        )

        st.success(
            f"Planificación operativa: para {mes_mayor} "
            f"se estiman {mayor['pasajeros_predichos']:,.0f} "
            "pasajeros. Se recomienda evaluar la capacidad "
            "de asientos y frecuencia de vuelos."
        )

        st.info(
            f"Estrategia comercial: para {mes_menor} "
            f"se estiman {menor['pasajeros_predichos']:,.0f} "
            "pasajeros. Se recomienda evaluar promociones "
            "para estimular la demanda."
        )

        st.caption(
            "Recomendaciones generadas automáticamente "
            "a partir de las predicciones del modelo. "
            "No constituyen decisiones operativas definitivas."
        )


        st.warning(
            "Estimaciones académicas con datos "
            "simulados. La incertidumbre aumenta "
            "en pronósticos de varios meses."
        )


# RENDIMIENTO DEL MODELO
elif menu == "📈 Rendimiento del modelo":

    st.title("📈 Evaluación de Machine Learning")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R²", f"{r2_modelo:.4f}")
    c2.metric("MAE", f"{mae_modelo:,.2f}")
    c3.metric("RMSE", f"{rmse_modelo:,.2f}")
    c4.metric("MAPE", f"{mape_modelo:.2f}%")
    st.subheader("Modelo predictivo")

    st.write("""
    Regresión lineal con variables históricas,
    rezagos de pasajeros, mes y ruta aérea.
    """)

    distribucion = pd.DataFrame({
        "Conjunto": [
            "Entrenamiento",
            "Prueba",
            "Excluidos por rezagos"
        ],
        "Registros": [770, 200, 30]
    })

    fig = px.pie(
        distribucion,
        names="Conjunto",
        values="Registros",
        hole=0.55,
        color_discrete_sequence=colores,
        template="plotly_dark",
        title="Distribución del conjunto de datos"
    )

    mostrar_grafico(fig)

    st.subheader("Interpretación de indicadores")

    st.write(f"""
    **R²:** El modelo explica el {r2_modelo * 100:.2f}%
    de la variabilidad observada en los datos de prueba.

    **MAE:** Error absoluto promedio de
    {mae_modelo:,.2f} pasajeros.

    **RMSE:** Raíz del error cuadrático medio de
    {rmse_modelo:,.2f} pasajeros.

    **MAPE:** Error porcentual absoluto promedio
    de {mape_modelo:.2f}%.
    """)

    if mape_modelo <= 5:
        st.success("El modelo cumple la meta de error del 5%.")
    else:
        st.warning("El modelo requiere una revisión.")


    st.caption(
        "Indicadores obtenidos durante el "
        "entrenamiento y evaluación inicial."
    )
    st.divider()

    st.subheader("🧠 Funcionamiento del algoritmo")

    st.write("""
    El sistema utiliza regresión lineal múltiple,
    un algoritmo de aprendizaje supervisado que
    permite predecir la demanda de pasajeros.
    """)

    st.latex(
        r"\hat{y}=\beta_0+\beta_1x_1+\cdots+\beta_nx_n"
    )

    modelo_entrenado = joblib.load(
        Path(__file__).parent / "modelo_sky.pkl"
    )

    regresion = modelo_entrenado.named_steps["regresion"]

    variables = modelo_entrenado.named_steps[
        "preprocesamiento"
    ].get_feature_names_out()

    st.metric(
        "Intercepto del modelo",
        f"{regresion.intercept_:.6f}"
    )

    tabla_coeficientes = pd.DataFrame({
        "Variable": variables,
        "Coeficiente": regresion.coef_
    })

    st.subheader("Coeficientes aprendidos")

    st.dataframe(
        tabla_coeficientes,
        width="stretch",
        hide_index=True
    )

    st.info(
        "El algoritmo aprende los coeficientes "
        "minimizando la suma de los errores cuadrados."
    )

    st.divider()
    st.subheader("🧮 Simulador matemático del algoritmo")

    st.write(
        "Comprueba cómo el modelo calcula "
        "una predicción de pasajeros."
    )

    entrada = {}

    for variable in modelo_entrenado.feature_names_in_:

        if variable == "ruta":
            entrada[variable] = st.selectbox(
                "Seleccionar ruta",
                sorted(df_evaluacion["ruta"].unique()),
                key="sim_ruta"
            )

        elif variable == "mes":
            entrada[variable] = st.selectbox(
                "Mes de predicción",
                list(range(1, 13)),
                key="sim_mes"
            )

        elif variable == "promedio_3":
            continue

        else:
            entrada[variable] = st.number_input(
                variable,
                min_value=0,
                value=10000,
                key=f"sim_{variable}"
            )

    if "promedio_3" in modelo_entrenado.feature_names_in_:
        entrada["promedio_3"] = (
            entrada["rezago_1"] +
            entrada["rezago_2"] +
            entrada["rezago_3"]
        ) / 3

    datos_simulador = pd.DataFrame([entrada])

    datos_simulador = datos_simulador[
        modelo_entrenado.feature_names_in_
    ]

    if st.button("Calcular predicción matemática"):

        transformados = modelo_entrenado.named_steps[
            "preprocesamiento"
        ].transform(datos_simulador)

        if hasattr(transformados, "toarray"):
            transformados = transformados.toarray()

        valores = np.asarray(transformados).ravel()

        aportes = valores * regresion.coef_

        resultado = regresion.intercept_ + aportes.sum()

        prediccion = modelo_entrenado.predict(
            datos_simulador
        )[0]

        detalle = pd.DataFrame({
            "Variable": variables,
            "Valor": valores,
            "Coeficiente": regresion.coef_,
            "Multiplicacion": aportes
        })

        st.dataframe(detalle, hide_index=True)

        st.write(f"Intercepto: {regresion.intercept_:.4f}")

        st.write(f"Suma de aportes: {aportes.sum():.4f}")

        st.metric(
            "Resultado matemático",
            f"{resultado:,.2f} pasajeros"
        )

        st.metric(
            "Predicción del algoritmo",
            f"{prediccion:,.2f} pasajeros"
        )

        if np.isclose(resultado, prediccion):
            st.success(
                "Validación correcta: ambos resultados coinciden."
            )
    st.divider()

    st.subheader("📊 Comparación de modelos predictivos")

    comparacion = pd.read_csv(
        Path(__file__).parent / "comparacion_modelos.csv"
    )

    st.write(
        "Los cuatro modelos fueron evaluados "
        "utilizando los mismos 200 registros de prueba."
    )

    st.dataframe(
        comparacion.round(4),
        width="stretch",
        hide_index=True
    )

    fig_mape = px.bar(
        comparacion,
        x="Modelo",
        y="MAPE",
        color="Modelo",
        text_auto=".2f",
        title="Comparación del error MAPE (%)",
        template="plotly_dark"
    )

    st.plotly_chart(fig_mape, width="stretch")

    fig_rmse = px.bar(
        comparacion,
        x="Modelo",
        y="RMSE",
        color="Modelo",
        text_auto=".2f",
        title="Comparación del error RMSE",
        template="plotly_dark"
    )

    st.plotly_chart(fig_rmse, width="stretch")

    mejor = comparacion.loc[
        comparacion["MAPE"].idxmin()
    ]

    error_base = comparacion.iloc[0]["MAPE"]

    mejora = (
        (error_base - mejor["MAPE"]) / error_base
    ) * 100

    st.subheader("Selección del mejor modelo")

    st.success(
        f"Modelo con menor MAPE: {mejor['Modelo']}"
    )

    a, b, c = st.columns(3)

    a.metric("R²", f"{mejor['R2']:.4f}")
    b.metric("MAPE", f"{mejor['MAPE']:.2f}%")
    c.metric("Reducción del error", f"{mejora:.2f}%")

    st.write(
        "El modelo seleccionado permite mejorar "
        "la estimación de la demanda y apoyar "
        "la planificación de vuelos y recursos."
    )

    st.caption(
        "Evaluación sobre datos históricos simulados. "
        "Los resultados no garantizan el mismo "
        "rendimiento con datos futuros reales."
    )

    st.divider()

    st.subheader("📅 Validación cruzada temporal")

    st.write(
        "El modelo fue evaluado mediante TimeSeriesSplit "
        "con cinco divisiones cronológicas, manteniendo "
        "separados los 200 registros de prueba final."
    )

    validacion = pd.read_csv(
        Path(__file__).parent / "validacion_temporal.csv"
    )

    st.dataframe(
        validacion.round(4),
        width="stretch",
        hide_index=True
    )

    promedios = validacion[
        ["R2", "MAE", "RMSE", "MAPE"]
    ].mean()

    a, b = st.columns(2)

    a.metric("R² promedio", f"{promedios['R2']:.4f}")
    b.metric("MAE promedio", f"{promedios['MAE']:.2f}")

    c, d = st.columns(2)

    c.metric("RMSE promedio", f"{promedios['RMSE']:.2f}")
    d.metric("MAPE promedio", f"{promedios['MAPE']:.2f}%")

    fig_cv = px.bar(
        validacion,
        x="Division",
        y="MAPE",
        text_auto=".2f",
        title="Error MAPE por división temporal",
        template="plotly_dark",
        color_discrete_sequence=["#2DD4BF"]
    )

    fig_cv.add_hline(
        y=5,
        line_dash="dash",
        line_color="#FBBF24",
        annotation_text="Meta propuesta: 5%"
    )

    fig_cv.update_xaxes(dtick=1)

    st.plotly_chart(fig_cv, width="stretch")

    fig_rmse_cv = px.line(
        validacion,
        x="Division",
        y="RMSE",
        markers=True,
        title="Evolución del RMSE por división",
        template="plotly_dark",
        color_discrete_sequence=["#A78BFA"]
    )

    fig_rmse_cv.update_xaxes(dtick=1)

    st.plotly_chart(fig_rmse_cv, width="stretch")

    desviacion = validacion["MAPE"].std()

    st.write(
        f"Desviación estándar del MAPE: "
        f"{desviacion:.2f} puntos porcentuales."
    )

    cumplimiento = (validacion["MAPE"] <= 5).sum()

    if cumplimiento == len(validacion):
        st.success(
            f"Las {cumplimiento} divisiones cumplen "
            "la meta propuesta de MAPE menor o igual al 5%."
        )
    else:
        st.warning(
            f"{cumplimiento} divisiones cumplen la meta."
        )

    st.subheader("⚠️ Limitaciones del algoritmo")

    st.markdown("""
    - Los datos utilizados son históricos simulados.
    - El modelo no incorpora precios de combustible,
      clima, competencia ni eventos extraordinarios.
    - La regresión lineal puede presentar limitaciones
      ante cambios bruscos de la demanda.
    - Las predicciones dependen de la calidad de los
      datos históricos.
    - La validación utiliza rezagos observados y no
      garantiza igual precisión en pronósticos
      consecutivos de varios meses.
    - Los rezagos y su promedio presentan dependencia
      lineal, por lo que sus coeficientes no deben
      interpretarse como efectos causales independientes.
    """)

    st.info(
        "Se recomienda actualizar los datos y evaluar "
        "mensualmente el rendimiento del modelo."
    )



# DATA WAREHOUSE
elif menu == "🗄️ Data Warehouse":

    st.title("🗄️ Data Warehouse en la nube")

    st.success(
        "Conexión activa con Supabase - PostgreSQL"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Tablas del esquema", 5)
    c2.metric("Registros de demanda", len(df))
    c3.metric("Rutas", df["ruta"].nunique())

    st.subheader("Arquitectura dimensional")

    st.graphviz_chart("""
    digraph {
        rankdir=TB;
        bgcolor="#211442";

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#7839df",
            fontcolor="white",
            color="#39efd0"
        ];

        edge [color="#39efd0"];

        dim_ruta -> fact_demanda;
        dim_tiempo -> fact_demanda;
        dim_ruta -> fact_prediccion;
        dim_tiempo -> fact_prediccion;
        dim_modelo -> fact_prediccion;
    }
    """)

    st.subheader("Registros almacenados")

    st.dataframe(
        df[[
            "fecha",
            "ruta",
            "pasajeros_reales",
            "conjunto"
        ]],
        use_container_width=True,
        hide_index=True
    )


# CHATBOT
elif menu == "💬 Chatbot":

    st.title("💬 Asistente SKY Analytics")

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">
            VIRTUAL ASSISTANT
        </div>
        <h1>Tu asistente inteligente</h1>
        <p>
            Consulta información de rutas,
            pasajeros y pronósticos de demanda.
        </p>
    </div>
    """, unsafe_allow_html=True)

  
    st.success("Chatbot de Telegram integrado con SKY Analytics.")

    st.link_button(
        "💬 Abrir chatbot de Telegram",
        "https://t.me/SkyAnalyticsUC_bot"
    )




# PIE DE PAGINA
st.divider()

st.caption(
    "✈ SKY Analytics | Universidad Continental | "
    "Ingeniería de Sistemas | Proyecto académico "
    "independiente con datos simulados."
)
