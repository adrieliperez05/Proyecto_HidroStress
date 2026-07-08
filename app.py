from datetime import date, timedelta
from pathlib import Path
import base64
import hashlib
import math
import ee
import pandas as pd
import plotly.express as px
import streamlit as st
import folium
from streamlit_folium import st_folium
from src.config import load_config
from src.gee_utils import (
    init_gee, get_site_indicators,
    point_buffer, sentinel_composite,
    modis_lst, chirps_precip,
    image_tile_url, site_time_series,
)
from src.alerts import risk_level
from src.maps import base_map, add_gee_tile_layer, render_map
from src.info import GLOSSARY, INTEGRANTES


# =========================================================
# CONFIGURACIÓN GENERAL
# =========================================================
st.set_page_config(
    page_title="HidroStress",
    page_icon="img/icono.png",
    layout="wide"
)

cfg = load_config()
sites = cfg["sites"]
IMG_DIR = Path("img")


# =========================================================
# UTILIDADES VISUALES
# =========================================================
def image_to_base64(path: Path):
    """Convierte una imagen local a base64 para usarla en HTML/CSS."""
    if not path.exists():
        return None
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def image_data_uri(path: Path):
    encoded = image_to_base64(path)
    if not encoded:
        return None
    suffix = path.suffix.lower().replace(".", "") or "png"
    if suffix == "jpg":
        suffix = "jpeg"
    return f"data:image/{suffix};base64,{encoded}"


def fmt(value, decimals=2, suffix=""):
    """Formatea números evitando errores cuando vienen como None/NaN."""
    try:
        if pd.isna(value):
            return "N/D"
        return f"{float(value):.{decimals}f}{suffix}"
    except Exception:
        return "N/D"


def make_component_key(prefix, *values):
    """Crea una key distinta cuando cambian los filtros del mapa.

    Esto obliga a Streamlit/Folium a reconstruir el componente visual
    cuando cambian fecha, sitio, indicador, radio o mapa base.
    """
    raw = "|".join([prefix, *[str(v) for v in values]])
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def render_map_dynamic(m, height=560, key=None):
    """Renderiza mapas Folium con una key dinámica."""
    return st_folium(m, width=None, height=height, key=key)


def zoom_for_buffer(buffer_m=None):
    """
    Zoom fijo para que el mapa mantenga una escala visual aproximada de
    500 m / 3000 ft, como la vista de referencia suministrada.
    No depende del radio seleccionado.
    """
    return 14


def buffer_bounds(lat, lon, buffer_m):
    """Calcula límites aproximados para enfocar el mapa sobre el buffer del sitio."""
    delta_lat = buffer_m / 111_320
    cos_lat = max(math.cos(math.radians(lat)), 0.01)
    delta_lon = buffer_m / (111_320 * cos_lat)
    return [
        [lat - delta_lat, lon - delta_lon],
        [lat + delta_lat, lon + delta_lon],
    ]


def add_base_tiles(m, selected_base="CartoDB claro"):
    """Agrega varias opciones de mapa base al mapa Folium."""
    base_layers = {
        "CartoDB claro": {
            "tiles": "CartoDB positron",
            "attr": "© OpenStreetMap contributors © CARTO",
        },
        "OpenStreetMap": {
            "tiles": "OpenStreetMap",
            "attr": "© OpenStreetMap contributors",
        },
        "Satelital / Terreno": {
            "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            "attr": "Tiles © Esri — Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community",
        },
    }

    for name, layer in base_layers.items():
        folium.TileLayer(
            tiles=layer["tiles"],
            attr=layer["attr"],
            name=name,
            overlay=False,
            control=True,
            show=(name == selected_base),
        ).add_to(m)

    return m


def focused_site_map(site, selected_base="CartoDB claro", buffer_m=3000):
    """Crea un mapa centrado en el sitio seleccionado con zoom fijo de referencia."""
    lat = site["lat"]
    lon = site["lon"]
    zoom_start = zoom_for_buffer(buffer_m)

    m = folium.Map(
        location=[lat, lon],
        zoom_start=zoom_start,
        tiles=None,
        control_scale=True,
    )
    add_base_tiles(m, selected_base)

    folium.Circle(
        location=[lat, lon],
        radius=buffer_m,
        color="#1d4f7a",
        weight=2,
        fill=False,
        tooltip=f"Radio de análisis: {buffer_m} m",
    ).add_to(m)

    folium.Marker(
        location=[lat, lon],
        tooltip=site["name"],
        popup=f"<b>{site['name']}</b><br>{site['province']}",
    ).add_to(m)

    return m


def add_one_month(d: date) -> date:
    """Suma un mes calendario a una fecha."""
    year = d.year + (d.month // 12)
    month = 1 if d.month == 12 else d.month + 1
    max_day = [31, 29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28,
               31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1]
    return date(year, month, min(d.day, max_day))


def date_range_slider(label="Rango de fechas", key="date_range"):
    """Slider de fecha inicial y final. Exige mínimo un mes calendario."""
    min_date = date(2019, 1, 1)
    max_date = date.today()
    default_start = date.fromisoformat(cfg["app"].get("default_start_date", "2024-01-01"))
    default_end = date.fromisoformat(cfg["app"].get("default_end_date", "2024-12-31"))
    default_end = min(default_end, max_date)

    selected_start, selected_end = st.slider(
        label,
        min_value=min_date,
        max_value=max_date,
        value=(default_start, default_end),
        format="YYYY-MM-DD",
        key=key,
    )

    min_end = add_one_month(selected_start)
    if selected_end < min_end:
        st.warning(
            "Selecciona un rango mínimo de 1 mes entre la fecha inicial y la fecha final."
        )
        return None

    # GEE usa fecha final exclusiva, por eso se suma un día.
    gee_end = selected_end + timedelta(days=1)
    return {
        "start_date": selected_start.isoformat(),
        "end_date": gee_end.isoformat(),
        "display_start": selected_start.isoformat(),
        "display_end": selected_end.isoformat(),
    }


def render_header():
    logo_uri = image_data_uri(IMG_DIR / "icono.png")
    logo_html = (
        f'<img src="{logo_uri}" class="header-logo" alt="HidroStress logo">'
        if logo_uri
        else '<div class="header-logo-fallback">HS</div>'
    )

    st.markdown(
        f"""
        <div class="top-header">
            <div class="brand-area">
                {logo_html}
                <div>
                    <div style="margin-top:40px;"</div>
                    <div class="brand-title">HidroStress</div>
                    <div class="brand-subtitle">Sistema geoespacial para el monitoreo de estrés hídrico en la Riviera Pacífica de Panamá (Panamá Oeste y Coclé)</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero():
    fondo_uri = image_data_uri(IMG_DIR / "fondo.png")
    iconobur_uri = image_data_uri(IMG_DIR / "iconobur.png")

    if fondo_uri:
        hero_background = (
            f"background-image: linear-gradient(90deg, rgba(10, 28, 43, .88), "
            f"rgba(20, 58, 92, .68), rgba(20, 58, 92, .25)), url('{fondo_uri}');"
        )
    else:
        hero_background = "background: linear-gradient(135deg, #0a1c2b, #143a5c, #4fae8c);"

    logo_demo = (
        f'<img src="{iconobur_uri}" class="hero-logo-img" alt="Demostración logo HidroStress">'
        if iconobur_uri
        else '<div class="hero-logo-fallback">HidroStress</div>'
    )

    st.markdown(
        f"""
        <section class="hero-section" style="{hero_background}">
            <div class="hero-left">
                <h1>El agua de nuestras playas y su información para todos.</h1>
                <p>
                    Panamá Oeste y Coclé bajo la lupa satelital. HidroStress transforma datos
                    geoespaciales en mapas claros e información comprensible para que comunidades,
                    estudiantes y autoridades puedan actuar antes de que el estrés hídrico sea irreversible.
                </p>
                <a class="cta-button" href="#seccion-informativa">Informate</a>
            </div>
            <div class="hero-right">
                {logo_demo}
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_info_module():
    st.markdown('<span id="seccion-informativa"></span>', unsafe_allow_html=True)
    st.markdown("## Sección informativa")
    st.caption("Información sobre HidroStress")

    tab1, tab2, tab3 = st.tabs(["Conceptos Importantes", "Glosario de índices", "ODS"])

    with tab1:
        st.markdown(
            """
            ### Estrés hídrico 
            Es una condición donde la vegetación, manglares, humedales o comunidades tienen menor
            disponibilidad de agua de la necesaria. En zonas de playa puede observarse como vegetación
            seca, reducción de humedales, aumento de temperatura superficial y menor precipitación.
            El estrés hídrico en zonas costeras no solo afecta la disponibilidad de agua dulce para comunidades: 
            impacta directamente la salud de ecosistemas que funcionan como barreras naturales, hábitats de fauna 
            silvestre y reguladores climáticos. Los manglares, por ejemplo, requieren condiciones específicas de 
            aporte hídrico para sobrevivir; su degradación afecta la pesca artesanal, la protección costera y la 
            biodiversidad marina asociada.

            ### Datos geoespaciales
            Son útiles ya que permiten observar cambios en grandes zonas de forma frecuente y con bajo costo,
            especialmente donde no hay estaciones de medición en campo.
            Google Earth Engine ofrece acceso gratuito a décadas de imágenes satelitales. Combinar esta plataforma con herramientas 
            de visualización como Streamlit y Folium permite construir soluciones accesibles sin requerir grandes presupuestos.


            ### Área de estudio
            El área de estudio abarca las zonas costeras del Pacífico panameño correspondientes a las provincias de Panamá Oeste y Coclé.
            Especificamente los siguientes sitios: Playa Coronado, Punta Chame, San Carlos, Santa Clara, Farrallón/Playa Blanca,
            Río Hato, Antón y sus alrededores, Punta Barco/Chame.
            Esta región presenta un gradiente climático que va de subhúmedo a seco estacional, con una marcada estación seca entre diciembre y abril, 
            lo que la hace especialmente vulnerable a episodios de estrés hídrico asociados a fenómenos como El Niño o períodos de sequía prolongada.
            """
        )

    with tab2:
        for term, definition in GLOSSARY.items():
            with st.expander(term):
                st.write(definition)

    with tab3:
        for nombre, cedula in INTEGRANTES.items():
            with st.expander(nombre):
                st.write(cedula)

def render_risk_cards(df):
    if df.empty:
        st.info("No hay datos disponibles para mostrar en el indicador.")
        return

    ordered = df.sort_values("puntaje", ascending=True, na_position="last") if "puntaje" in df else df
    cols = st.columns(3)

    for i, row in ordered.iterrows():
        with cols[i % 3]:
            color = row.get("color", "#64748b")
            st.markdown(
                f"""
                <div class="risk-card" style="background:{color}">
                    <h4>{row.get('emoji', '⚪')} {row.get('sitio', 'Sitio sin nombre')}</h4>
                    <p><b>Riesgo:</b> {row.get('riesgo', 'N/D')} · <b>Puntaje:</b> {row.get('puntaje', 'N/D')}</p>
                    <p>
                        <b>NDVI:</b> {fmt(row.get('NDVI'), 2)} ·
                        <b>NDMI:</b> {fmt(row.get('NDMI'), 2)}<br>
                        <b>LST:</b> {fmt(row.get('LST_C'), 1, ' °C')} ·
                        <b>Lluvia:</b> {fmt(row.get('PRECIP_MM'), 0, ' mm')}
                    </p>
                    <small>{row.get('recomendacion', 'Sin recomendación disponible.')}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )


# =========================================================
# ESTILOS CSS
# =========================================================
st.markdown(
    """
    <style>
        /* =========================================================
           PALETA DE COLORES — verdes claros, azules marinos y tono oscuro
           (No se modifican los colores rojo/amarillo/verde del semáforo
           de riesgo hídrico: esos provienen de los datos calculados en
           src/alerts.py y de las paletas "vis" de las capas satelitales).
           ========================================================= */
        :root {
            --hs-verde-claro: #d9f2e6;
            --hs-verde-claro-2: #a9e6c8;
            --hs-verde-medio: #4fae8c;
            --hs-azul-marino: #143a5c;
            --hs-azul-marino-2: #1d4f7a;
            --hs-azul-marino-3: #274f6e;
            --hs-oscuro: #0a1c2b;
            --hs-texto-suave: #4a6377;
            --hs-borde: #cfe3da;
        }

        html {
            scroll-behavior: smooth;
            box-sizing: border-box;
        }

        /* ---------------------------------------------------------
           AJUSTE DE TAMAÑO / RESPONSIVIDAD
           Evita que la app se vea demasiado angosta, muy grande o
           desbordada según el tamaño de la ventana del navegador.
           --------------------------------------------------------- */
        [data-testid="stAppViewContainer"],
        [data-testid="stAppViewContainer"] > .main {
            width: 100%;
        }
        .block-container {
            padding-top: 0.6rem;
            padding-bottom: 2rem;
            padding-left: clamp(0.8rem, 2vw, 2.2rem);
            padding-right: clamp(0.8rem, 2vw, 2.2rem);
            max-width: min(1320px, 96vw);
            margin-left: auto;
            margin-right: auto;
            width: 100%;
        }
        #MainMenu, footer, header {visibility: visible;}

        .top-header {
            width: 100%;
            min-height: 74px;
            background: #ffffff;
            border: 1px solid var(--hs-borde);
            border-radius: 0 0 22px 22px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            padding: 0.7rem 1rem;
            box-shadow: 0 8px 22px rgba(10, 28, 43, 0.08);
            margin-bottom: .45rem;
        }
        .brand-area {
            display: flex;
            align-items: center;
            gap: .8rem;
        }
        .header-logo {
            height: 70px;
            width: 70px;
            object-fit: contain;
            border-radius: 14px;
        }
        .header-logo-fallback {
            height: 70px;
            width: 70px;
            border-radius: 14px;
            background: var(--hs-azul-marino);
            color: white;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
        }
        .brand-title {
            font-size: clamp(1.5rem, 2.2vw, 2.0rem);
            font-weight: 800;
            color: var(--hs-oscuro);
            line-height: 1.1;
        }
        .brand-subtitle {
            font-size: clamp(0.95rem, 1.3vw, 1.2rem);
            color: var(--hs-texto-suave);
            margin-top: .1rem;
        }

        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 0.35rem;
            background: #ffffff;
            border: 1px solid var(--hs-borde);
            border-radius: 18px;
            padding: .45rem;
            box-shadow: 0 8px 22px rgba(10, 28, 43, 0.06);
            flex-wrap: wrap;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            border-radius: 14px;
            padding: .55rem .95rem;
            color: var(--hs-oscuro);
            font-weight: 700;
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            background: var(--hs-verde-claro);
            color: var(--hs-azul-marino);
        }

        .hero-section {
            min-height: clamp(380px, 62vh, 580px);
            border-radius: 30px;
            background-size: cover !important;
            background-position: center !important;
            display: grid;
            grid-template-columns: 1.2fr .8fr;
            gap: 2rem;
            align-items: center;
            padding: clamp(2rem, 4vw, 4.2rem) clamp(1.5rem, 5vw, 4.5rem);
            margin-top: 1rem;
            margin-bottom: 2.2rem;
            overflow: hidden;
            box-shadow: 0 24px 60px rgba(10, 28, 43, .22);
        }
        .hero-left h1 {
            color: white;
            font-family: Arial, Helvetica, sans-serif;
            font-size: clamp(2rem, 4.5vw, 4.6rem);
            line-height: 1.05;
            letter-spacing: -0.05em;
            margin: 0 0 1.2rem 0;
            max-width: 850px;
        }
        .hero-left p {
            color: rgba(255,255,255,.93);
            font-size: clamp(1rem, 1.4vw, 1.3rem);
            line-height: 1.6;
            max-width: 760px;
            margin-bottom: 2rem;
        }
        .cta-button {
            display: inline-block;
            background: #ffffff;
            color: var(--hs-azul-marino) !important;
            font-size: 1.1rem;
            font-weight: 800;
            text-decoration: none !important;
            padding: 1rem 2.5rem;
            border-radius: 14px;
            box-shadow: 0 12px 25px rgba(10, 28, 43, .22);
        }
        .cta-button:hover {
            transform: translateY(-1px);
            box-shadow: 0 14px 30px rgba(10, 28, 43, .28);
        }
        .hero-right {
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .hero-logo-img {
            width: min(360px, 95%);
            height: auto;
            object-fit: contain;
            filter: drop-shadow(0 18px 35px rgba(0,0,0,.28));
        }
        .hero-logo-fallback {
            width: min(360px, 95%);
            aspect-ratio: 1;
            border-radius: 38px;
            background: rgba(255,255,255,.92);
            color: var(--hs-azul-marino);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 2.2rem;
            font-weight: 900;
            box-shadow: 0 18px 35px rgba(10, 28, 43, .25);
        }

        .section-card {
            padding: 1rem;
            border-radius: 18px;
            background: #f2f9f5;
            border: 1px solid var(--hs-borde);
            margin-bottom: .7rem;
        }
        .risk-card {
            padding: 1.05rem;
            border-radius: 18px;
            color: white;
            margin-bottom: .85rem;
            min-height: 205px;
            box-shadow: 0 10px 24px rgba(10, 28, 43, .18);
        }
        .risk-card h4 {
            margin-top: 0;
            margin-bottom: .45rem;
            color: white;
        }
        /* Nota: el fondo de .risk-card llega dinámicamente desde los datos
           (rojo/amarillo/verde del semáforo de riesgo hídrico) y no se toca aquí. */
        .risk-card p, .risk-card small { color: white; }
        .gee-status {
            padding: .85rem 1rem;
            border-radius: 16px;
            background: var(--hs-verde-claro);
            border: 1px solid var(--hs-verde-claro-2);
            color: var(--hs-azul-marino);
            font-weight: 700;
            margin: .8rem 0 1rem 0;
        }
        .gee-error {
            padding: .85rem 1rem;
            border-radius: 16px;
            background: #fef2f2;
            border: 1px solid #fecaca;
            color: #991b1b;
            font-weight: 700;
            margin: .8rem 0 1rem 0;
        }

        @media (max-width: 900px) {
            .hero-section {
                grid-template-columns: 1fr;
                padding: 2.5rem 1.6rem;
                min-height: auto;
            }
            .hero-right { justify-content: flex-start; }
            .hero-logo-img, .hero-logo-fallback { width: min(250px, 80%); }
            .top-header { border-radius: 0 0 18px 18px; }
        }

        @media (max-width: 640px) {
            .block-container { max-width: 100vw; }
            .brand-title { font-size: 1.3rem; }
            .brand-subtitle { font-size: 0.9rem; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# INICIALIZACIÓN DE GOOGLE EARTH ENGINE
# =========================================================
render_header()

ok, msg = init_gee()
if not ok:
    st.markdown(f'<div class="gee-error">❌ {msg}</div>', unsafe_allow_html=True)
    st.stop()


# =========================================================
# CACHÉ DE DATOS
# =========================================================
@st.cache_data(ttl=60 * 60 * 6, show_spinner="Calculando indicadores con Google Earth Engine...")
def load_all_indicators(start_date, end_date, buffer_m):
    rows = []
    for site in sites:
        try:
            row = get_site_indicators(site, start_date, end_date, buffer_m)
            risk = risk_level(row, cfg["risk_weights"], cfg["thresholds"])
            rows.append({**row, **risk})
        except Exception as exc:
            rows.append({
                "sitio": site["name"],
                "provincia": site["province"],
                "lat": site["lat"],
                "lon": site["lon"],
                "error": str(exc),
            })
    return pd.DataFrame(rows)


@st.cache_data(ttl=60 * 60 * 24, show_spinner="Extrayendo serie temporal...")
def load_ts(site, start_year, end_year, buffer_m):
    return site_time_series(site, start_year, end_year, buffer_m)


# =========================================================
# NAVEGACIÓN SUPERIOR POR TABS
# =========================================================
tab_inicio, tab_monitoreo, tab_mapa, tab_temporal, tab_datos = st.tabs(
    ["Inicio", "Monitoreo", "Mapa geoespacial", "Análisis Temporal", "Datos y Descargas"]
)


# =========================================================
# TAB 1: INICIO
# =========================================================
with tab_inicio:
    st.markdown(f'<div class="gee-status">✅ {msg}</div>', unsafe_allow_html=True)
    render_hero()
    render_info_module()


# =========================================================
# TAB 2: MONITOREO
# =========================================================
with tab_monitoreo:
    st.markdown("## Monitoreo general")
    st.caption("Resumen de indicadores satelitales y riesgo hídrico por sitio monitoreado.")

    filter_cols = st.columns([1.5, 1])
    with filter_cols[0]:
        date_filter = date_range_slider("Filtro de fechas", key="monitoreo_date_range")
    with filter_cols[1]:
        buffer_m = st.slider(
            "Radio de análisis por sitio (m)",
            500,
            6000,
            cfg["app"]["default_buffer_m"],
            step=500,
            key="monitoreo_buffer",
        )

    if date_filter:
        df = load_all_indicators(date_filter["start_date"], date_filter["end_date"], buffer_m)
        risks = {r["sitio"]: r for _, r in df.dropna(subset=["sitio"]).iterrows()}
        valid = df.dropna(subset=["puntaje"]) if "puntaje" in df.columns else df

        st.markdown(
            f"**Periodo analizado:** {date_filter['display_start']} a {date_filter['display_end']}"
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sitios monitoreados", len(df))
        c2.metric("NDVI promedio", fmt(valid["NDVI"].mean(), 2) if "NDVI" in valid else "N/D")
        c3.metric(
            "Precipitación prom.",
            fmt(valid["PRECIP_MM"].mean(), 0, " mm") if "PRECIP_MM" in valid else "N/D",
        )
        c4.metric("LST promedio", fmt(valid["LST_C"].mean(), 1, " °C") if "LST_C" in valid else "N/D")

        st.markdown("### Mapa general de riesgo")
        render_map(base_map(sites, risks), height=560)

        st.markdown("### Indicador por sitio")
        render_risk_cards(df)


# =========================================================
# TAB 3: MAPA GEOESPACIAL
# =========================================================
with tab_mapa:
    st.markdown("## Mapa geoespacial")
    st.caption("Visualización de capas satelitales calculadas en Google Earth Engine.")

    cols = st.columns([1, 1, 1, 1])
    with cols[0]:
        selected_site_name_map = st.selectbox(
            "Sitio",
            [s["name"] for s in sites],
            key="map_site",
        )
    with cols[1]:
        indicator = st.selectbox(
            "Capa a visualizar",
            ["NDVI", "NDWI", "NDMI", "LST_C", "PRECIP_MM"],
            key="map_indicator",
        )
    with cols[2]:
        selected_base_map = st.selectbox(
            "Mapa base",
            ["CartoDB claro", "OpenStreetMap", "Satelital / Terreno"],
            index=2,
            key="map_base_layer",
            help="La vista satelital ayuda a reconocer bosques, manglares, arena, playas y cuerpos de agua.",
        )
    with cols[3]:
        map_buffer_m = st.slider(
            "Radio de análisis (m)",
            500,
            6000,
            cfg["app"]["default_buffer_m"],
            step=500,
            key="map_buffer",
        )

    date_filter_map = date_range_slider("Filtro de fechas", key="map_date_range")

    if date_filter_map:
        selected_site_map = next(s for s in sites if s["name"] == selected_site_name_map)
        roi = point_buffer(selected_site_map["lon"], selected_site_map["lat"], map_buffer_m)

        if indicator in ["NDVI", "NDWI", "NDMI"]:
            img = sentinel_composite(roi, date_filter_map["start_date"], date_filter_map["end_date"]).select(indicator)
            vis = {
                "NDVI": {"min": -0.2, "max": 0.8, "palette": ["brown", "yellow", "green"]},
                "NDWI": {"min": -0.6, "max": 0.6, "palette": ["orange", "white", "blue"]},
                "NDMI": {"min": -0.4, "max": 0.6, "palette": ["brown", "yellow", "blue"]},
            }[indicator]
        elif indicator == "LST_C":
            img = modis_lst(roi, date_filter_map["start_date"], date_filter_map["end_date"])
            vis = {"min": 20, "max": 42, "palette": ["blue", "yellow", "red"]}
        else:
            img = chirps_precip(roi, date_filter_map["start_date"], date_filter_map["end_date"])
            vis = {"min": 0, "max": 350, "palette": ["white", "cyan", "blue", "navy"]}

        tile_url = image_tile_url(img, vis)

        map_key = make_component_key(
            "gee_map",
            selected_site_name_map,
            indicator,
            selected_base_map,
            date_filter_map["start_date"],
            date_filter_map["end_date"],
            map_buffer_m,
        )

        layer_name = (
            f"{indicator} · {selected_site_name_map} · "
            f"{date_filter_map['display_start']} a {date_filter_map['display_end']}"
        )

        m = focused_site_map(
            selected_site_map,
            selected_base=selected_base_map,
            buffer_m=map_buffer_m,
        )
        add_gee_tile_layer(m, tile_url, layer_name)

        st.markdown(
            f"**Sitio:** {selected_site_name_map}  ·  "
            f"**Periodo:** {date_filter_map['display_start']} a {date_filter_map['display_end']}  ·  "
            f"**Mapa base:** {selected_base_map}"
        )

        render_map_dynamic(m, height=650, key=map_key)


# =========================================================
# TAB 4: ANÁLISIS TEMPORAL
# =========================================================
with tab_temporal:
    st.markdown("## Análisis Temporal")
    st.caption("Serie temporal anual de indicadores por sitio seleccionado.")

    col_a, col_b = st.columns([1, 1])
    with col_a:
        selected_site_name_ts = st.selectbox(
            "Sitio",
            [s["name"] for s in sites],
            key="temporal_site",
        )
    with col_b:
        ts_buffer_m = st.slider(
            "Radio de análisis (m)",
            500,
            6000,
            cfg["app"]["default_buffer_m"],
            step=500,
            key="temporal_buffer",
        )

    start_year, end_year = st.slider(
        "Rango de años",
        2019,
        date.today().year,
        (2021, min(2024, date.today().year)),
        key="temporal_years",
    )

    selected_site_ts = next(s for s in sites if s["name"] == selected_site_name_ts)
    ts = load_ts(selected_site_ts, start_year, end_year, ts_buffer_m)

    st.dataframe(ts, width="stretch")

    if "NDVI" in ts.columns and "NDMI" in ts.columns:
        fig = px.line(
            ts,
            x="year",
            y=["NDVI", "NDMI"],
            markers=True,
            title=f"NDVI y NDMI anual · {selected_site_name_ts}",
        )
        st.plotly_chart(fig, width="stretch")

    if "PRECIP_MM" in ts.columns:
        fig2 = px.bar(
            ts,
            x="year",
            y="PRECIP_MM",
            title=f"Precipitación anual acumulada estimada por CHIRPS · {selected_site_name_ts}",
        )
        st.plotly_chart(fig2, width="stretch")


# =========================================================
# TAB 5: DATOS Y DESCARGAS
# =========================================================
with tab_datos:
    st.markdown("## Datos y descargas")
    st.caption("Exportación de los indicadores calculados por Google Earth Engine.")

    filter_cols = st.columns([1.5, 1])
    with filter_cols[0]:
        date_filter_data = date_range_slider("Filtro de fechas", key="data_date_range")
    with filter_cols[1]:
        data_buffer_m = st.slider(
            "Radio de análisis por sitio (m)",
            500,
            6000,
            cfg["app"]["default_buffer_m"],
            step=500,
            key="data_buffer",
        )

    if date_filter_data:
        df_data = load_all_indicators(
            date_filter_data["start_date"],
            date_filter_data["end_date"],
            data_buffer_m,
        )
        df_data.insert(0, "fecha_inicio", date_filter_data["display_start"])
        df_data.insert(1, "fecha_final", date_filter_data["display_end"])

        st.dataframe(df_data, width="stretch")

        csv = df_data.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Descargar CSV",
            csv,
            f"hidrostress_indicadores_{date_filter_data['display_start']}_{date_filter_data['display_end']}.csv",
            "text/csv",
        )

        st.markdown("### Metadatos")
        st.json(
            {
                "Sentinel-2": "COPERNICUS/S2_SR_HARMONIZED · NDVI, NDWI, NDMI",
                "MODIS LST": "MODIS/061/MOD11A2 · Temperatura superficial",
                "CHIRPS": "UCSB-CHG/CHIRPS/DAILY · Precipitación acumulada",
                "ROI": f"Buffer circular de {data_buffer_m} m por sitio",
                "fecha_inicio": date_filter_data["display_start"],
                "fecha_final": date_filter_data["display_end"],
            }
        )
