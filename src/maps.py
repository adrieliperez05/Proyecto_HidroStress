import folium
from streamlit_folium import st_folium


def base_map(sites, risks=None, zoom_start=9):
    m = folium.Map(location=[8.45, -80.02], zoom_start=zoom_start, tiles="CartoDB positron")
    risks = risks or {}
    for site in sites:
        r = risks.get(site["name"], {})
        color = r.get("color", "blue")
        tooltip = f"{site['name']} · {r.get('emoji', '')} {r.get('riesgo', 'Sin calcular')}"
        popup = f"""
        <b>{site['name']}</b><br>
        Provincia: {site['province']}<br>
        Riesgo: {r.get('riesgo', 'Sin calcular')}<br>
        Puntaje: {r.get('puntaje', 'N/D')}<br>
        {site.get('notes','')}
        """
        folium.CircleMarker(
            location=[site["lat"], site["lon"]],
            radius=8,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            tooltip=tooltip,
            popup=folium.Popup(popup, max_width=320),
        ).add_to(m)
    return m


def add_gee_tile_layer(m, tile_url, name, opacity=0.65):
    folium.raster_layers.TileLayer(
        tiles=tile_url,
        attr="Google Earth Engine",
        name=name,
        overlay=True,
        control=True,
        opacity=opacity,
    ).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m


def render_map(m, height=560, key=None):
    return st_folium(m, width=None, height=height, key=key)
