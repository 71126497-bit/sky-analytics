import streamlit as st
import base64
from pathlib import Path
from database import conectar_supabase


BASE_DIR = Path(__file__).resolve().parent


def obtener_cliente():
    if "auth_cliente" not in st.session_state:
        st.session_state["auth_cliente"] = conectar_supabase()

    return st.session_state["auth_cliente"]


def mostrar_autenticacion():

    supabase = obtener_cliente()

    ruta_fondo = BASE_DIR / "assets" / "fondo_sky.jpg"

    if ruta_fondo.exists():
        fondo = base64.b64encode(
            ruta_fondo.read_bytes()
        ).decode()

        imagen = f"url('data:image/jpeg;base64,{fondo}')"
    else:
        imagen = "none"
        st.warning("No se encontro assets/fondo_sky.jpg")

    st.markdown("""
<style>

.stApp {
    background-color: #10152f;
    background-image:
        linear-gradient(
            90deg,
            rgba(5,12,35,0.20),
            rgba(12,10,40,0.55)
        ),
        FONDO_SKY !important;
    background-size: cover !important;
    background-position: center !important;
    background-attachment: fixed !important;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1500px;
    padding-top: 2rem;
    padding-left: 4%;
    padding-right: 4%;
}

.sky-marca {
    font-size: 32px;
    font-weight: 800;
    color: white;
    padding-top: 15px;
}

.sky-marca span {
    color: #24e1ed;
}

.sky-portada {
    padding-top: 220px;
    padding-bottom: 30px;
}

.sky-etiqueta {
    color: #67f6ff;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 4px;
}

.sky-titulo {
    font-size: clamp(34px, 4vw, 65px);
    font-weight: 850;
    color: white;
    line-height: 1.1;
    margin: 20px 0;
    text-shadow: 0 3px 15px #00000080;
}

.sky-titulo span {
    color: #24e1ed;
}

.sky-descripcion {
    color: #ffffff;
    font-size: 19px;
    line-height: 1.6;
    border-left: 4px solid #a855f7;
    padding-left: 18px;
    max-width: 560px;
    text-shadow: 0 2px 8px #000000;
}

.st-key-panel_login {
    background: linear-gradient(
        135deg,
        rgba(28,24,65,0.88),
        rgba(12,26,52,0.78)
    );
    backdrop-filter: blur(18px);
    border: 1px solid #b9a1ff;
    border-radius: 30px;
    padding: 32px;
    box-shadow:
        0 0 25px #a855f750,
        0 0 50px #00d9ff20;
}

.login-titulo {
    color: white;
    font-size: 32px;
    font-weight: 800;
    text-align: center;
    margin: 10px 0;
}

.login-subtitulo {
    color: #e0e7ff;
    text-align: center;
    font-size: 15px;
    margin-bottom: 25px;
}

[data-testid="stForm"] {
    background: transparent;
    border: none;
    padding: 0;
}

[data-testid="stTextInput"] input {
    background: rgba(255,255,255,0.09);
    color: white;
    min-height: 48px;
    border-radius: 12px;
}

[data-testid="stTextInput"] label {
    color: white;
    font-weight: 600;
}

[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(
        90deg,
        #a32df5,
        #3567ff,
        #00cdb5
    );
    color: white;
    border: none;
    border-radius: 14px;
    min-height: 52px;
    font-size: 16px;
    font-weight: 700;
    box-shadow: 0 5px 20px #6d28d940;
}

[data-testid="stFormSubmitButton"] button:hover {
    color: white;
    filter: brightness(1.2);
}

[data-baseweb="tab"] {
    color: white;
    font-weight: 600;
}

.sky-footer {
    color: #e0e7ff;
    font-size: 12px;
    text-shadow: 0 2px 5px black;
    margin-top: 25px;
}

@media (max-width: 768px) {
    .sky-portada {
        padding-top: 40px;
        padding-bottom: 20px;
    }

    .st-key-panel_login {
        padding: 20px;
    }
}

</style>
""".replace("FONDO_SKY", imagen),
        unsafe_allow_html=True
    )

    logo_col, marca_col = st.columns([1, 9])

    with logo_col:
        ruta_logo = BASE_DIR / "logo.png"

        if ruta_logo.exists():
            st.image(str(ruta_logo), width=100)

    with marca_col:
        st.markdown(
            '<div class="sky-marca">'
            'SKY <span>Analytics</span> ✈'
            '</div>',
            unsafe_allow_html=True
        )

    izquierda, derecha = st.columns(
        [1.25, 1],
        gap="large"
    )

    with izquierda:

        st.markdown("""
<div class="sky-portada">
<div class="sky-etiqueta">AVIATION INTELLIGENCE</div>
<div class="sky-titulo">El futuro de la aviación está en <span>los datos.</span></div>
<div class="sky-descripcion">Predicción inteligente de la demanda mensual de pasajeros por ruta para optimizar la planificación aérea y apoyar la toma de decisiones.</div>
</div>
""", unsafe_allow_html=True)

    with derecha:

        with st.container(key="panel_login"):

            st.markdown("""
<div style="text-align:center;font-size:55px;color:#29e4ef;">✈</div>
<div class="login-titulo">Bienvenido a SKY Analytics</div>
<div class="login-subtitulo">Accede a la plataforma de análisis y predicción de demanda aérea.</div>
""", unsafe_allow_html=True)

            tab1, tab2 = st.tabs([
                "🔐 Iniciar sesión",
                "👤 Crear cuenta"
            ])

            with tab1:

                with st.form("form_login"):

                    correo = st.text_input(
                        "Correo electrónico",
                        placeholder="correo@ejemplo.com"
                    )

                    password = st.text_input(
                        "Contraseña",
                        type="password",
                        placeholder="Ingresa tu contraseña"
                    )

                    ingresar = st.form_submit_button(
                        "✈ Ingresar a SKY Analytics",
                        width="stretch"
                    )

                if ingresar:

                    if not correo.strip() or not password:

                        st.warning(
                            "Completa todos los campos."
                        )

                    else:

                        try:

                            respuesta = (
                                supabase.auth
                                .sign_in_with_password({
                                    "email": correo.strip(),
                                    "password": password
                                })
                            )

                            if respuesta.user and respuesta.session:

                                st.session_state["usuario"] = {
                                    "id": respuesta.user.id,
                                    "correo": respuesta.user.email,
                                    "nombre": (
                                        respuesta.user.user_metadata
                                        or {}
                                    ).get("nombre", "Usuario")
                                }

                                st.rerun()

                        except Exception:

                            st.error(
                                "Verifica tus credenciales "
                                "y confirma tu correo."
                            )

            with tab2:

                with st.form("form_registro"):

                    nombre = st.text_input(
                        "Nombre completo",
                        placeholder="Ingresa tu nombre"
                    )

                    nuevo_correo = st.text_input(
                        "Correo electrónico",
                        placeholder="correo@ejemplo.com"
                    )

                    nueva_password = st.text_input(
                        "Crear contraseña",
                        type="password",
                        placeholder="Mínimo 8 caracteres"
                    )

                    confirmar_password = st.text_input(
                        "Confirmar contraseña",
                        type="password"
                    )

                    registrar = st.form_submit_button(
                        "Crear mi cuenta",
                        width="stretch"
                    )

                if registrar:

                    if not all([
                        nombre.strip(),
                        nuevo_correo.strip(),
                        nueva_password,
                        confirmar_password
                    ]):

                        st.warning(
                            "Completa todos los campos."
                        )

                    elif len(nueva_password) < 8:

                        st.warning(
                            "Utiliza al menos 8 caracteres."
                        )

                    elif nueva_password != confirmar_password:

                        st.error(
                            "Las contraseñas no coinciden."
                        )

                    else:

                        try:

                            supabase.auth.sign_up({
                                "email": nuevo_correo.strip(),
                                "password": nueva_password,
                                "options": {
                                    "data": {
                                        "nombre": nombre.strip()
                                    }
                                }
                            })

                            st.success(
                                "Solicitud enviada. "
                                "Revisa tu correo electrónico "
                                "para confirmar tu cuenta."
                            )

                        except Exception:

                            st.error(
                                "No se pudo completar "
                                "el registro."
                            )

            st.caption(
                "🔒 Autenticación mediante Supabase"
            )

    st.markdown("""
<div class="sky-footer">Universidad Continental · Ingeniería de Sistemas · 2026<br>Proyecto académico independiente con datos simulados.</div>
""", unsafe_allow_html=True)


def usuario_autenticado():

    if "usuario" not in st.session_state:
        return False

    try:

        supabase = obtener_cliente()
        respuesta = supabase.auth.get_user()

        if respuesta and respuesta.user:

            return (
                respuesta.user.id
                == st.session_state["usuario"]["id"]
            )

    except Exception:
        pass

    st.session_state.pop("usuario", None)

    return False


def cerrar_sesion():

    try:

        supabase = obtener_cliente()
        supabase.auth.sign_out()

    except Exception:

        st.error("No se pudo cerrar la sesión.")
        return

    for clave in list(st.session_state.keys()):
        del st.session_state[clave]

    st.rerun()
