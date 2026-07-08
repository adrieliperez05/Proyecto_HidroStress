import json
from datetime import date
import ee
import pandas as pd
import streamlit as st


def init_gee():
    """Inicializa Google Earth Engine.

    Local: ejecuta `earthengine authenticate` o usa `ee.Authenticate()` una vez.
    Streamlit Cloud: usa un service account guardado en st.secrets.
    """
    try:
        if "gee" in st.secrets and "private_key_json" in st.secrets["gee"]:
            key_dict = dict(st.secrets["gee"]["private_key_json"])
            service_account = st.secrets["gee"].get("service_account", key_dict.get("client_email"))
            project = st.secrets["gee"].get("project", key_dict.get("project_id"))
            credentials = ee.ServiceAccountCredentials(
                service_account,
                key_data=json.dumps(key_dict),
            )
            ee.Initialize(credentials, project=project)
        else:
            # Funciona en local después de `earthengine authenticate`.
            ee.Initialize()
        return True, "Conexión con Google Earth Engine activa."
    except Exception as exc:
        return False, f"No se pudo inicializar GEE: {exc}"


def point_buffer(lon, lat, buffer_m=3000):
    return ee.Geometry.Point([lon, lat]).buffer(buffer_m)


def mask_s2_clouds(image):
    """Máscara simple usando SCL de Sentinel-2 SR Harmonized."""
    scl = image.select("SCL")
    valid = (
        scl.neq(3)   # cloud shadow
        .And(scl.neq(8))   # medium cloud
        .And(scl.neq(9))   # high cloud
        .And(scl.neq(10))  # cirrus
        .And(scl.neq(11))  # snow/ice
    )
    return image.updateMask(valid).divide(10000).copyProperties(image, ["system:time_start"])


def sentinel_composite(roi, start_date, end_date):
    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 65))
        .map(mask_s2_clouds)
    )
    img = col.median().clip(roi)
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndwi = img.normalizedDifference(["B3", "B8"]).rename("NDWI")
    ndmi = img.normalizedDifference(["B8", "B11"]).rename("NDMI")
    return img.addBands([ndvi, ndwi, ndmi])


def modis_lst(roi, start_date, end_date):
    img = (
        ee.ImageCollection("MODIS/061/MOD11A2")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
        .select("LST_Day_1km")
        .mean()
        .multiply(0.02)
        .subtract(273.15)
        .rename("LST_C")
        .clip(roi)
    )
    return img


def chirps_precip(roi, start_date, end_date):
    img = (
        ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
        .select("precipitation")
        .sum()
        .rename("PRECIP_MM")
        .clip(roi)
    )
    return img


def reduce_mean(image, roi, scale=30):
    data = image.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=roi,
        scale=scale,
        maxPixels=1e9,
        bestEffort=True,
    ).getInfo()
    return data


def get_site_indicators(site, start_date, end_date, buffer_m=3000):
    roi = point_buffer(site["lon"], site["lat"], buffer_m)
    s2 = sentinel_composite(roi, start_date, end_date)
    lst = modis_lst(roi, start_date, end_date)
    ppt = chirps_precip(roi, start_date, end_date)

    s2_stats = reduce_mean(s2.select(["NDVI", "NDWI", "NDMI"]), roi, scale=20)
    lst_stats = reduce_mean(lst, roi, scale=1000)
    ppt_stats = reduce_mean(ppt, roi, scale=5500)

    out = {
        "sitio": site["name"],
        "provincia": site["province"],
        "lat": site["lat"],
        "lon": site["lon"],
        "NDVI": s2_stats.get("NDVI"),
        "NDWI": s2_stats.get("NDWI"),
        "NDMI": s2_stats.get("NDMI"),
        "LST_C": lst_stats.get("LST_C"),
        "PRECIP_MM": ppt_stats.get("PRECIP_MM"),
    }
    return out


def month_range(year, month):
    start = date(year, month, 1)
    if month == 12:
        end = date(year + 1, 1, 1)
    else:
        end = date(year, month + 1, 1)
    return start.isoformat(), end.isoformat()


def image_tile_url(image, vis_params):
    map_id = ee.Image(image).getMapId(vis_params)
    return map_id["tile_fetcher"].url_format


def site_time_series(site, start_year=2019, end_year=2024, buffer_m=3000):
    """Serie anual simple para exposición: mediana anual NDVI/NDMI y precipitación anual."""
    rows = []
    for year in range(start_year, end_year + 1):
        start, end = f"{year}-01-01", f"{year}-12-31"
        try:
            rows.append(get_site_indicators(site, start, end, buffer_m))
            rows[-1]["year"] = year
        except Exception:
            rows.append({"sitio": site["name"], "year": year})
    return pd.DataFrame(rows)
