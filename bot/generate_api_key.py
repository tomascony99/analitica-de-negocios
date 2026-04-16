import os
from dotenv import load_dotenv
from py_clob_client.client import ClobClient
from py_clob_client.constants import POLYGON

# Cargar las variables del archivo .env
load_dotenv()

# Obtener la clave privada del entorno
PRIVATE_KEY = os.getenv("PRIVATE_KEY")

# Verificar que exista la clave
if not PRIVATE_KEY:
    raise ValueError("No se encontró la PRIVATE_KEY en el archivo .env")

# Configuración para Polymarket
HOST = "https://clob.polymarket.com"
CHAIN_ID = POLYGON  # 137, que corresponde a Polygon Mainnet

# Crear el cliente de Polymarket con tu clave privada
client = ClobClient(host=HOST, key=PRIVATE_KEY, chain_id=CHAIN_ID)

# Generar (o recuperar) tus credenciales de API
try:
    api_creds = client.create_or_derive_api_creds()
    print("✅ API Key generada exitosamente:")
    print("API Key:", api_creds.api_key)
    print("Secret:", api_creds.api_secret)
    print("Passphrase:", api_creds.api_passphrase)
except Exception as e:
    print("❌ Error generando API Key:")
    print(e)

