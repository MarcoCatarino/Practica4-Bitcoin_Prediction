import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import requests
import warnings
import yfinance as yf
warnings.filterwarnings('ignore')

# Configuración de la página
st.set_page_config(
    page_title="Predicción de Bitcoin con Prophet",
    page_icon="₿",
    layout="wide"
)

st.title("₿ Predicción del Bitcoin (S.T)")
st.markdown("**Práctica 4 - Minería de Datos | Implementación con Streamlit**")
st.markdown("---")

# PASO 1: Cargar y preparar los datos (adaptado del código original)
@st.cache_data
def cargar_datos_csv(archivo_csv):
    """Función adaptada del código original para cargar CSV"""
    try:
        df = pd.read_csv(archivo_csv, sep=';')
        
        # Convertir columna de fecha y eliminar zona horaria
        df['timeClose'] = pd.to_datetime(df['timeClose'], errors='coerce').dt.tz_localize(None)
        
        # Filtrar columnas necesarias
        df = df[['timeClose', 'close']].dropna()
        
        # Renombrar como Prophet requiere
        df = df.rename(columns={'timeClose': 'ds', 'close': 'y'})
        return df
    except Exception as e:
        st.error(f"Error cargando CSV: {str(e)}")
        return None

@st.cache_data
def obtener_datos_yahoo():
    """Obtener datos históricos de Bitcoin desde Yahoo Finance - datos completos desde 2015"""
    try:
        # Obtener datos de Bitcoin desde Yahoo Finance
        ticker = "BTC-USD"
        start_date = "2015-01-01"  # Cambiado de 2017 a 2015
        end_date = datetime.now().strftime("%Y-%m-%d")
        
        # Descargar datos usando yfinance
        btc_data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        
        if btc_data.empty:
            st.warning("No se pudieron obtener datos de Yahoo Finance")
            return None
        
        # Convertir a DataFrame con formato del código original
        df = btc_data.reset_index()
        
        # Usar precio de cierre y renombrar columnas
        df = df[['Date', 'Close']].copy()
        df.columns = ['timeClose', 'close']
        
        # Asegurar que no hay valores nulos
        df = df.dropna()
        
        # Renombrar como Prophet requiere
        df = df.rename(columns={'timeClose': 'ds', 'close': 'y'})
        
        return df
        
    except Exception as e:
        st.warning(f"Error obteniendo datos de Yahoo Finance: {str(e)}")
        return None

@st.cache_data
def obtener_datos_coingecko():
    """Obtener datos de CoinGecko API - últimos 365 días con plan gratuito"""
    try:
        url = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
        params = {
            'vs_currency': 'usd',
            'days': '365',  # Plan gratuito: solo últimos 365 días
            'interval': 'daily'
        }
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        response = requests.get(url, params=params, headers=headers, timeout=15)
        
        if response.status_code == 429:
            st.warning("Límite de rate excedido en CoinGecko API.")
            return None
        elif response.status_code == 401:
            st.warning("CoinGecko requiere API key para datos extensos.")
            return None
        
        response.raise_for_status()
        data = response.json()
        
        # Convertir a DataFrame
        prices = data['prices']
        df = pd.DataFrame(prices, columns=['timestamp', 'close'])
        
        # Convertir timestamp a datetime
        df['timeClose'] = pd.to_datetime(df['timestamp'], unit='ms')
        df = df[['timeClose', 'close']].dropna()
        
        # Renombrar como Prophet requiere
        df = df.rename(columns={'timeClose': 'ds', 'close': 'y'})
        
        return df
        
    except Exception as e:
        st.warning(f"CoinGecko API no disponible: {str(e)}")
        return None

@st.cache_data
def generar_datos_ejemplo():
    """Generar datos de ejemplo basados en patrones reales de Bitcoin - desde 2015"""
    fecha_inicio = pd.to_datetime('2015-01-01')  # Cambiado de 2017 a 2015
    fecha_fin = pd.to_datetime('today')
    fechas = pd.date_range(start=fecha_inicio, end=fecha_fin, freq='D')
    
    # Generar precios basados en la historia real de Bitcoin
    np.random.seed(42)
    n_dias = len(fechas)
    
    # Precios base simulando la evolución histórica real desde 2015
    precios = []
    precio_inicial = 300  # Precio inicial más bajo para 2015
    
    for i, fecha in enumerate(fechas):
        # Simular eventos históricos importantes
        dias_desde_inicio = i
        
        # Tendencia base con eventos importantes ajustada para incluir 2015-2016
        if dias_desde_inicio < 730:  # 2015-2016
            precio_base = precio_inicial + 700 * (dias_desde_inicio / 730)  # Crecimiento gradual
        elif dias_desde_inicio < 850:  # Hasta dic 2017
            precio_base = 1000 + 19000 * ((dias_desde_inicio - 730) / 120)  # Rally 2017
        elif dias_desde_inicio < 1095:  # 2018
            precio_base = 20000 * (0.2 + 0.8 * np.exp(-3 * (dias_desde_inicio - 850) / 245))
        elif dias_desde_inicio < 1460:  # 2019
            precio_base = 3500 + 6500 * ((dias_desde_inicio - 1095) / 365)
        elif dias_desde_inicio < 1825:  # 2020
            if dias_desde_inicio < 1530:  # Crash COVID
                precio_base = 10000 * (0.5 + 0.5 * np.cos(np.pi * (dias_desde_inicio - 1460) / 70))
            else:  # Rally 2020
                precio_base = 6000 + 23000 * ((dias_desde_inicio - 1530) / 295)
        elif dias_desde_inicio < 2190:  # 2021
            precio_base = 29000 + 40000 * np.sin(np.pi * (dias_desde_inicio - 1825) / 365)
        else:  # 2022 en adelante
            precio_base = 16000 + 30000 * (0.7 + 0.3 * np.sin(2 * np.pi * (dias_desde_inicio - 2190) / 365))
        
        # Añadir volatilidad diaria
        volatilidad = np.random.normal(0, 0.03)
        precio_final = precio_base * (1 + volatilidad)
        precios.append(max(precio_final, 100))
    
    # Crear DataFrame con formato del código original
    df = pd.DataFrame({
        'timeClose': fechas,
        'close': precios
    })
    
    # Aplicar la misma transformación que en el código original
    df = df.rename(columns={'timeClose': 'ds', 'close': 'y'})
    
    return df

# PASO 2: Entrenar modelo (manteniendo la estructura original)
@st.cache_data
def entrenar_modelo(df):
    """Función del código original adaptada"""
    modelo = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=True
    )
    modelo.fit(df)
    return modelo

# PASO 3: Predecir n días (función original)
def predecir(modelo, dias):
    """Función original sin modificaciones"""
    futuro = modelo.make_future_dataframe(periods=dias)
    forecast = modelo.predict(futuro)
    return forecast

# PASO 4: Mostrar gráficos (adaptado para Streamlit y Plotly)
def mostrar_graficas(modelo, forecast, df):
    """Función adaptada del código original para Streamlit"""
    
    # Gráfica principal de predicción
    fig1 = go.Figure()
    
    # Datos históricos
    fig1.add_trace(go.Scatter(
        x=df['ds'],
        y=df['y'],
        mode='lines',
        name='Datos Históricos',
        line=dict(color='blue', width=2)
    ))
    
    # Predicción
    fig1.add_trace(go.Scatter(
        x=forecast['ds'],
        y=forecast['yhat'],
        mode='lines',
        name='Predicción',
        line=dict(color='red', width=2, dash='dash')
    ))
    
    # Intervalo de confianza
    fig1.add_trace(go.Scatter(
        x=forecast['ds'].tolist() + forecast['ds'][::-1].tolist(),
        y=forecast['yhat_upper'].tolist() + forecast['yhat_lower'][::-1].tolist(),
        fill='toself',
        fillcolor='rgba(255,0,0,0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        name='Intervalo de Confianza',
        showlegend=True
    ))
    
    fig1.update_layout(
        title="Predicción del Precio de Bitcoin",
        xaxis_title="Fecha",
        yaxis_title="Precio (USD)",
        height=600,  # Aumentado de 500 a 600
        hovermode='x unified',
        margin=dict(b=80)  # Margen inferior para separación
    )
    
    # Gráfica de componentes
    fig2 = make_subplots(
        rows=3, cols=1,
        subplot_titles=('Tendencia', 'Estacionalidad Semanal', 'Estacionalidad Anual'),
        vertical_spacing=0.12  # Aumentado de 0.08 a 0.12 para más separación
    )
    
    # Tendencia
    fig2.add_trace(go.Scatter(
        x=forecast['ds'],
        y=forecast['trend'],
        mode='lines',
        name='Tendencia',
        line=dict(color='green')
    ), row=1, col=1)
    
    # Estacionalidad semanal
    if 'weekly' in forecast.columns:
        fig2.add_trace(go.Scatter(
            x=forecast['ds'],
            y=forecast['weekly'],
            mode='lines',
            name='Semanal',
            line=dict(color='orange')
        ), row=2, col=1)
    
    # Estacionalidad anual
    if 'yearly' in forecast.columns:
        fig2.add_trace(go.Scatter(
            x=forecast['ds'],
            y=forecast['yearly'],
            mode='lines',
            name='Anual',
            line=dict(color='purple')
        ), row=3, col=1)
    
    fig2.update_layout(
        title="Componentes del Modelo",
        height=700,  # Aumentado de 600 a 700
        showlegend=False,
        margin=dict(b=80, t=100)  # Márgenes superior e inferior
    )
    
    return fig1, fig2

# PASO 5: Consultar predicción por fecha (adaptado para Streamlit)
def consultar_fecha(forecast, fecha_consulta):
    """Función adaptada del código original"""
    try:
        fecha_dt = pd.to_datetime(fecha_consulta).normalize()
        pred = forecast[forecast['ds'].dt.normalize() == fecha_dt]
        
        if not pred.empty:
            valor = pred['yhat'].values[0]
            limite_inf = pred['yhat_lower'].values[0]
            limite_sup = pred['yhat_upper'].values[0]
            return valor, limite_inf, limite_sup
        else:
            return None, None, None
    except:
        return None, None, None

# Interfaz de Streamlit
st.sidebar.header("Configuración")

# Opción de fuente de datos
fuente = st.sidebar.selectbox(
    "Fuente de datos:",
    ["Yahoo Finance", "CoinGecko API", "Datos de ejemplo", "Cargar CSV"]
)

# Selector de fecha para consulta específica
fecha_consulta_sidebar = st.sidebar.date_input(
    "Fecha para consulta específica:",
    value=datetime.now().date(),
    help="Selecciona una fecha para consultar su predicción"
)

# Configuración de predicción
dias_prediccion = st.sidebar.slider(
    "Días a predecir:",
    min_value=1,
    max_value=90,
    value=30,
    help="Número de días futuros a predecir"
)

# Cargar datos según la fuente seleccionada
df = None

if fuente == "Cargar CSV":
    pass  # Se maneja abajo en la sección específica

elif fuente == "Yahoo Finance":
    if st.sidebar.button("Obtener datos de Yahoo Finance"):
        with st.spinner("Descargando datos históricos desde 2015..."):
            df = obtener_datos_yahoo()
            if df is None:
                st.warning("Yahoo Finance no disponible, usando datos de ejemplo")
                df = generar_datos_ejemplo()

elif fuente == "CoinGecko API":
    if st.sidebar.button("Obtener datos de CoinGecko"):
        with st.spinner("Obteniendo datos de CoinGecko (últimos 365 días)..."):
            df = obtener_datos_coingecko()
            if df is None:
                st.warning("CoinGecko no disponible, usando datos de ejemplo")
                df = generar_datos_ejemplo()

else:  # Datos de ejemplo
    df = generar_datos_ejemplo()

# Mostrar datos si están disponibles
if df is not None:
    # Mostrar información de los datos cargados
    rango_fechas = f"{df['ds'].min().date()} a {df['ds'].max().date()}"
    st.success(f"Datos cargados: {len(df)} registros desde {rango_fechas}")
    
    # Mostrar estadísticas básicas
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Precio Actual", f"${df['y'].iloc[-1]:,.2f}")
    with col2:
        st.metric("Precio Máximo", f"${df['y'].max():,.2f}")
    with col3:
        st.metric("Precio Mínimo", f"${df['y'].min():,.2f}")
    with col4:
        st.metric("Registros", f"{len(df):,}")
    
    # Entrenar modelo y generar predicciones
    with st.spinner("Entrenando modelo Prophet..."):
        modelo = entrenar_modelo(df)
        forecast = predecir(modelo, dias_prediccion)
    
    # Tabs para organizar la información
    tab1, tab2, tab3, tab4 = st.tabs(["Datos de Entrada", "Predicción", "Componentes", "Consulta por Fecha"])
    
    with tab1:
        st.subheader("Visualizar los datos de entrada")
        
        # Gráfica de datos históricos
        fig_datos = px.line(df, x='ds', y='y', title="Datos Históricos de Bitcoin")
        fig_datos.update_layout(xaxis_title="Fecha", yaxis_title="Precio (USD)")
        st.plotly_chart(fig_datos, use_container_width=True)
        
        # Mostrar muestra de últimos 10 registros SOLO en este tab y SOLO si es fecha actual
        fecha_hoy = datetime.now().date()
        if fecha_consulta_sidebar == fecha_hoy:
            st.markdown("---")
            st.subheader("Muestra de datos (últimos 10 registros)")
            muestra = df.tail(10).copy()
            muestra['ds'] = muestra['ds'].dt.strftime('%Y-%m-%d')
            muestra['y'] = muestra['y'].round(2)
            muestra.columns = ['Fecha', 'Precio (USD)']
            st.dataframe(muestra, use_container_width=True)
        
        # Mostrar tabla de datos completos SOLO en este tab
        st.markdown("---")
        st.subheader("Tabla de datos completos")
        
        # Preparar tabla para mostrar
        tabla_completa = df.copy()
        tabla_completa['ds'] = tabla_completa['ds'].dt.strftime('%Y-%m-%d')
        tabla_completa['y'] = tabla_completa['y'].round(2)
        tabla_completa.columns = ['Fecha', 'Precio (USD)']
        
        # Mostrar información de la tabla
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"Total de registros: {len(tabla_completa)}")
        with col2:
            st.info(f"Período: {tabla_completa['Fecha'].iloc[0]} a {tabla_completa['Fecha'].iloc[-1]}")
        
        # Mostrar tabla con paginación
        st.dataframe(tabla_completa, use_container_width=True, height=400)
    
    with tab2:
        st.subheader("Ejecutar el modelo Prophet")
        
        # Mostrar gráficas con más separación
        fig1, fig2 = mostrar_graficas(modelo, forecast, df)
        st.plotly_chart(fig1, use_container_width=True)
        
        # Agregar separación visual entre gráficas
        st.markdown("---")
        
        # Mostrar predicciones futuras
        predicciones_futuras = forecast[forecast['ds'] > df['ds'].max()]
        if not predicciones_futuras.empty:
            st.subheader("Predicciones Futuras")
            pred_mostrar = predicciones_futuras[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
            pred_mostrar['ds'] = pred_mostrar['ds'].dt.strftime('%Y-%m-%d')
            pred_mostrar = pred_mostrar.round(2)
            pred_mostrar.columns = ['Fecha', 'Predicción', 'Límite Inferior', 'Límite Superior']
            st.dataframe(pred_mostrar, use_container_width=True)
    
    with tab3:
        st.subheader("Componentes del modelo")
        fig1, fig2 = mostrar_graficas(modelo, forecast, df)
        st.plotly_chart(fig2, use_container_width=True)
        
        st.info("""
        **Explicación de componentes:**
        - **Tendencia**: Dirección general del precio a largo plazo
        - **Estacionalidad Semanal**: Patrones que se repiten cada semana
        - **Estacionalidad Anual**: Patrones que se repiten cada año
        """)
    
    with tab4:
        st.subheader("Consultar una fecha específica para ver la predicción puntual")
        
        # Mostrar rango válido
        fecha_min = forecast['ds'].min().date()
        fecha_max = forecast['ds'].max().date()
        st.info(f"**Rango válido:** {fecha_min} a {fecha_max}")
        
        # Usar la fecha del sidebar
        fecha_a_consultar = fecha_consulta_sidebar
        
        # Mostrar fecha seleccionada
        st.write(f"**Fecha seleccionada:** {fecha_a_consultar}")
        
        # Consultar automáticamente
        valor, limite_inf, limite_sup = consultar_fecha(forecast, fecha_a_consultar)
        
        if valor is not None:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Predicción", f"${valor:.2f} USD")
            with col2:
                st.metric("Límite Inferior", f"${limite_inf:.2f}")
            with col3:
                st.metric("Límite Superior", f"${limite_sup:.2f}")
            
            st.success(f"Predicción para {fecha_a_consultar}: **${valor:.2f} USD**")
        else:
            st.error("Fecha fuera del rango de predicción.")

# Sección para cargar CSV (solo aparece cuando se selecciona CSV)
if fuente == "Cargar CSV":
    st.markdown("---")
    st.subheader("Cargar archivo CSV")
    
    archivo_subido = st.file_uploader(
        "Selecciona tu archivo CSV:",
        type=['csv'],
        help="El CSV debe tener formato: timeClose;close (separado por punto y coma)"
    )
    
    if archivo_subido:
        df_csv = cargar_datos_csv(archivo_subido)
        if df_csv is not None:
            # Actualizar df con los datos del CSV
            df = df_csv
            st.success(f"CSV cargado exitosamente: {len(df)} registros")
            st.rerun()  # Recargar la página para mostrar los nuevos datos
    
    st.info("""
    **Formato requerido del CSV:**
    - **Separador**: punto y coma (;)
    - **Columnas requeridas**: 
      - `timeClose`: fecha en formato datetime (ej: 2017-08-17 00:00:00)
      - `close`: precio de cierre numérico (ej: 4000.50)
    - **Ejemplo de línea**: 2017-08-17 00:00:00;4000.50
    """)

else:
    # Solo mostrar la advertencia si no hay datos cargados
    if df is None:
        st.warning("Por favor, carga un archivo CSV o selecciona una fuente de datos.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p><strong>Práctica 4: Predicción del precio del Bitcoin con Series Temporales</strong><br>
    <i>Marco Arturo Hernandez Catarino - 202200467</i></p>
</div>
""", unsafe_allow_html=True)