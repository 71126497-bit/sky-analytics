
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

from database import conectar_supabase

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

st.sidebar.divider()

menu = st.sidebar.radio(
    "MENÚ PRINCIPAL",
    [
        "🏠 Inicio",
        "📊 Dashboard",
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
        "82.80%"
    )

    c4.metric(
        "🎯 Error MAPE",
        "8.24%"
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

        st.warning(
            "Estimaciones académicas con datos "
            "simulados. La incertidumbre aumenta "
            "en pronósticos de varios meses."
        )


# RENDIMIENTO DEL MODELO
elif menu == "📈 Rendimiento del modelo":

    st.title("📈 Evaluación de Machine Learning")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("R²", "0.8280")
    c2.metric("MAE", "1,004.46")
    c3.metric("RMSE", "1,222.54")
    c4.metric("MAPE", "8.24%")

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

    st.write("""
    R²: el modelo explica el 82.8% de la
    variabilidad observada en la prueba.

    MAE: error absoluto medio de 1,004.46
    pasajeros.

    RMSE: error cuadrático medio expresado
    mediante su raíz, de 1,222.54 pasajeros.

    MAPE: error porcentual absoluto medio
    de 8.24%.
    """)

    st.caption(
        "Indicadores obtenidos durante el "
        "entrenamiento y evaluación inicial."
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

    st.info(
        "La integración con Telegram "
        "todavía está st.success("Chatbot de Telegram activo e integrado con SKY Analytics.")
st.link_button("Abrir chatbot de Telegram", "https://t.me/SkyAnalyticsUC_bot")."
    )


# PIE DE PAGINA
st.divider()

st.caption(
    "✈ SKY Analytics | Universidad Continental | "
    "Ingeniería de Sistemas | Proyecto académico "
    "independiente con datos simulados."
)
