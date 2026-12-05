
import os
import pandas as pd
import numpy as np
import joblib

from dotenv import load_dotenv
from database import conectar_supabase

from telegram import (
    Update,
    InlineKeyboardButton,
    InlineKeyboardMarkup
)

from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes
)

# CONFIGURACION
load_dotenv()

TOKEN = os.getenv("TELEGRAM_TOKEN")

if not TOKEN:
    raise ValueError("Falta TELEGRAM_TOKEN en .env")

supabase = conectar_supabase()
modelo = joblib.load("modelo_sky.pkl")

# CARGAR DATOS
def cargar_datos():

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


df = cargar_datos()
rutas = sorted(df["ruta"].unique())

# MENU PRINCIPAL
def menu_principal():

    botones = [
        [
            InlineKeyboardButton(
                "✈️ Consultar rutas",
                callback_data="rutas"
            )
        ],
        [
            InlineKeyboardButton(
                "📊 Demanda histórica",
                callback_data="demanda"
            )
        ],
        [
            InlineKeyboardButton(
                "🤖 Generar predicción",
                callback_data="predecir"
            )
        ],
        [
            InlineKeyboardButton(
                "📈 Indicadores del modelo",
                callback_data="indicadores"
            )
        ],
        [
            InlineKeyboardButton(
                "ℹ️ Sobre SKY Analytics",
                callback_data="informacion"
            )
        ]
    ]

    return InlineKeyboardMarkup(botones)


# COMANDO START
async def start(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    await update.message.reply_text(
        "✈️ ¡Bienvenido a SKY Analytics!\n\n"
        "Soy tu asistente inteligente de "
        "demanda aérea.\n\n"
        "Puedes consultar rutas, estadísticas "
        "y predicciones de pasajeros.\n\n"
        "👇 Selecciona una opción:",
        reply_markup=menu_principal()
    )


# SELECCION DE RUTAS
def botones_rutas(accion):

    botones = []

    for i, ruta in enumerate(rutas):

        botones.append([
            InlineKeyboardButton(
                f"✈️ {ruta}",
                callback_data=f"{accion}:{i}"
            )
        ])

    botones.append([
        InlineKeyboardButton(
            "🔙 Volver al menú",
            callback_data="menu"
        )
    ])

    return InlineKeyboardMarkup(botones)


# GENERAR PREDICCION
def predecir_demanda(ruta):

    datos = df[
        df["ruta"] == ruta
    ].sort_values("fecha")

    historial = datos[
        "pasajeros_reales"
    ].tolist()

    fecha = datos["fecha"].max()
    fecha = fecha + pd.DateOffset(months=1)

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
        int(round(modelo.predict(entrada)[0]))
    )

    return fecha, prediccion


# RESPUESTAS DEL CHATBOT
async def responder(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    consulta = update.callback_query
    await consulta.answer()

    opcion = consulta.data

    volver = InlineKeyboardMarkup([[
        InlineKeyboardButton(
            "🔙 Menú principal",
            callback_data="menu"
        )
    ]])

    if opcion == "menu":

        await consulta.edit_message_text(
            "✈️ SKY Analytics\n\n"
            "Selecciona una opción:",
            reply_markup=menu_principal()
        )

    elif opcion == "rutas":

        lista = "\n".join(
            f"✈️ {ruta}" for ruta in rutas
        )

        await consulta.edit_message_text(
            "🌎 Rutas disponibles:\n\n"
            + lista,
            reply_markup=volver
        )

    elif opcion == "demanda":

        await consulta.edit_message_text(
            "📊 Selecciona una ruta aérea:",
            reply_markup=botones_rutas("hist")
        )

    elif opcion.startswith("hist:"):

        indice = int(opcion.split(":")[1])
        ruta = rutas[indice]

        datos = df[df["ruta"] == ruta]

        total = datos["pasajeros_reales"].sum()
        promedio = datos["pasajeros_reales"].mean()
        maximo = datos["pasajeros_reales"].max()

        await consulta.edit_message_text(
            f"📊 DEMANDA HISTÓRICA\n\n"
            f"✈️ Ruta: {ruta}\n"
            f"👥 Total: {total:,} pasajeros\n"
            f"📈 Promedio mensual: {promedio:,.0f}\n"
            f"🏆 Máximo mensual: {maximo:,}\n"
            f"📅 Meses registrados: {len(datos)}\n\n"
            "Datos simulados con fines académicos.",
            reply_markup=volver
        )

    elif opcion == "predecir":

        await consulta.edit_message_text(
            "🤖 Selecciona una ruta para "
            "generar una predicción:",
            reply_markup=botones_rutas("pred")
        )

    elif opcion.startswith("pred:"):

        indice = int(opcion.split(":")[1])
        ruta = rutas[indice]

        fecha, prediccion = predecir_demanda(ruta)

        await consulta.edit_message_text(
            "🤖 PREDICCIÓN INTELIGENTE\n\n"
            f"✈️ Ruta: {ruta}\n"
            f"📅 Periodo: {fecha.strftime('%m/%Y')}\n"
            f"👥 Pasajeros estimados: {prediccion:,}\n\n"
            "🧠 Modelo: Regresión lineal\n"
            "📈 R²: 96.12%\n"
            "🎯 MAPE: 3.76%\n\n"
            "Estimación basada en datos simulados.",
            reply_markup=volver
        )

    
    elif opcion == "indicadores":

        await consulta.edit_message_text(
            "📈 RENDIMIENTO DEL MODELO\n\n"
            "🧠 Regresión lineal múltiple\n"
            "📊 R²: 0.9612\n"
            "🎯 MAPE: 3.76%\n"
            "📉 MAE: 450.75 pasajeros\n"
            "📉 RMSE: 580.89 pasajeros\n\n"
            "✅ Cumple la meta de error del 5%\n\n"
            "🗄️ Registros originales: 1000\n"
            "📚 Entrenamiento: 770\n"
            "🧪 Prueba: 200\n"
            "⚙️ Registros excluidos por rezagos: 30",
            reply_markup=volver
        )



    elif opcion == "informacion":

        await consulta.edit_message_text(
            "✈️ SKY ANALYTICS\n\n"
            "Sistema predictivo de demanda "
            "mensual de pasajeros por ruta aérea.\n\n"
            "☁️ Supabase - PostgreSQL\n"
            "🧠 Machine Learning\n"
            "📊 Business Intelligence\n"
            "🌐 Streamlit\n"
            "💬 Telegram\n\n"
            "🎓 Universidad Continental\n"
            "Ingeniería de Sistemas\n\n"
            "Proyecto académico independiente "
            "con datos simulados.",
            reply_markup=volver
        )


# INICIAR CHATBOT
def main():

    app = Application.builder().token(TOKEN).build()

    app.add_handler(
        CommandHandler("start", start)
    )

    app.add_handler(
        CallbackQueryHandler(responder)
    )

    print("================================")
    print("SKY ANALYTICS BOT")
    print("Chatbot iniciado correctamente")
    print("Esperando mensajes de Telegram...")
    print("================================")

  
    render_url = os.getenv("RENDER_EXTERNAL_URL")

    if render_url:
        puerto = int(os.getenv("PORT", "10000"))
        secreto = os.environ["WEBHOOK_SECRET"]

        app.run_webhook(
            listen="0.0.0.0",
            port=puerto,
            url_path="telegram",
            webhook_url=f"{render_url}/telegram",
            secret_token=secreto
        )

    else:
        app.run_polling()


if __name__ == "__main__":
    main()
