
import os
from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

def conectar_supabase() -> Client:
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise ValueError("Faltan las credenciales de Supabase")

    return create_client(SUPABASE_URL, SUPABASE_KEY)


if __name__ == "__main__":
    supabase = conectar_supabase()

    respuesta = supabase.table("dim_ruta").select("*").execute()

    print("Conexion exitosa con Supabase")
    print("Rutas encontradas:", len(respuesta.data))
