# -*- coding: utf-8 -*-
# Executed by generate_02_notebook.py

NOTEBOOK_CELL_PIECES: list[tuple[str, str]] = []

NOTEBOOK_CELL_PIECES.append(
    (
        "md",
        """# 2. Загрузка наших данных

Ищем `data.parquet`, `target.parquet`, при необходимости — `data.xlsx` (листы `data` и `target`).""",
    )
)

NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''BASE = Path(".").resolve()

def find_first(glob_pat: str):
    cands = sorted(BASE.rglob(glob_pat), key=lambda p: len(str(p)))
    return cands[0] if cands else None

p_data_pq = find_first("**/data.parquet")
p_target_pq = find_first("**/target.parquet")
p_xlsx = find_first("**/data.xlsx")

if p_data_pq and p_target_pq:
    print("Используем parquet:", p_data_pq, p_target_pq)
    try:
        import pyarrow.parquet as pq

        _want_d = [
            "h3_index",
            "customer_id",
            "count",
            "sum",
            "avg",
            "min",
            "max",
            "std",
            "count_distinct",
            "datetime_id",
            "mcc_code",
        ]
        _want_t = ["h3_index", "customer_id"]
        _names_d = set(pq.read_schema(p_data_pq).names)
        _names_t = set(pq.read_schema(p_target_pq).names)
        _cols_d = [c for c in _want_d if c in _names_d]
        _cols_t = [c for c in _want_t if c in _names_t]
        if len(_cols_d) >= 5 and "h3_index" in _cols_d:
            print("Читаем data.parquet только по колонкам:", _cols_d)
            data = pd.read_parquet(p_data_pq, columns=_cols_d)
        else:
            data = pd.read_parquet(p_data_pq)
        if len(_cols_t) >= 2:
            print("Читаем target.parquet только по колонкам:", _cols_t)
            target = pd.read_parquet(p_target_pq, columns=_cols_t)
        else:
            target = pd.read_parquet(p_target_pq)
    except Exception as e:
        print("Parquet без column-pruning:", e)
        data = pd.read_parquet(p_data_pq)
        target = pd.read_parquet(p_target_pq)
elif p_xlsx:
    print("Parquet не найден — читаем Excel", p_xlsx)
    data = pd.read_excel(p_xlsx, sheet_name="data")
    target = pd.read_excel(p_xlsx, sheet_name="target")
else:
    raise FileNotFoundError("Нет data.parquet/target.parquet и data.xlsx")

print("data.shape", data.shape)
print("target.shape", target.shape)
display(data.head())
print("data.columns", list(data.columns))
print("target.columns", list(target.columns))
print("unique h3_index (data)", data["h3_index"].nunique())
print("unique customer_id (data)", data["customer_id"].nunique())
for col in ["datetime_id", "mcc_code"]:
    if col in data.columns:
        print(f"unique {col}", data[col].nunique())
print("пропуски data\n", data.isna().sum())
print("дубликаты data (all cols)", data.duplicated().sum())
print("пропуски target\n", target.isna().sum())
''',
    )
)

NOTEBOOK_CELL_PIECES.append(("md", "# 3. H3 compatibility wrappers"))
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''def get_resolution(cell):
    if hasattr(h3, "get_resolution"):
        return h3.get_resolution(cell)
    return h3.h3_get_resolution(cell)


def cell_to_latlng(cell):
    if hasattr(h3, "cell_to_latlng"):
        return h3.cell_to_latlng(cell)
    return h3.h3_to_geo(cell)


def cell_to_boundary(cell):
    if hasattr(h3, "cell_to_boundary"):
        return h3.cell_to_boundary(cell)
    return h3.h3_to_geo_boundary(cell)


def latlng_to_cell(lat, lon, resolution):
    if hasattr(h3, "latlng_to_cell"):
        return h3.latlng_to_cell(lat, lon, resolution)
    return h3.geo_to_h3(lat, lon, resolution)


RES = get_resolution(str(data["h3_index"].iloc[0]))
print("H3 resolution", RES)
''',
    )
)

NOTEBOOK_CELL_PIECES.append(("md", "# 4. GeoDataFrame H3-ячеек"))
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''all_h3 = pd.Index(pd.unique(pd.concat([data["h3_index"], target["h3_index"]], ignore_index=True))).astype(str)
rows = []
for hx in all_h3:
    lat, lon = cell_to_latlng(hx)
    boundary = cell_to_boundary(hx)
    ring = [(float(lo), float(la)) for la, lo in boundary]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    poly = Polygon(ring)
    rows.append({"h3_index": hx, "center_lat": float(lat), "center_lon": float(lon), "geometry": poly})

h3_base = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
print(h3_base.shape)
h3_base.head()
''',
    )
)

NOTEBOOK_CELL_PIECES.append(("md", "# 5. Агрегация транзакций по H3"))
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''g = data.groupby("h3_index", as_index=False)
agg = g.agg(
    rows_count=("h3_index", "size"),
    tx_count_total=("count", "sum"),
    tx_sum_total=("sum", "sum"),
    tx_avg_mean=("avg", "mean"),
    tx_min_min=("min", "min"),
    tx_max_max=("max", "max"),
    tx_std_mean=("std", "mean"),
    tx_count_distinct_total=("count_distinct", "sum"),
    unique_customers=("customer_id", pd.Series.nunique),
)
if "datetime_id" in data.columns:
    agg = agg.merge(
        data.groupby("h3_index")["datetime_id"].nunique().reset_index(name="unique_datetime_buckets"),
        on="h3_index",
        how="left",
    )
else:
    agg["unique_datetime_buckets"] = 0
if "mcc_code" in data.columns:
    agg = agg.merge(
        data.groupby("h3_index")["mcc_code"].nunique().reset_index(name="unique_mcc"),
        on="h3_index",
        how="left",
    )
else:
    agg["unique_mcc"] = 0

uc = agg["unique_customers"].replace(0, np.nan)
agg["avg_tx_per_customer"] = (agg["tx_count_total"] / uc).fillna(0.0)
agg["amount_per_customer"] = (agg["tx_sum_total"] / uc).fillna(0.0)
agg["amount_per_tx"] = (agg["tx_sum_total"] / agg["tx_count_total"].replace(0, np.nan)).fillna(0.0)
agg["unique_customers"] = agg["unique_customers"].fillna(0).astype(int)
''',
    )
)

NOTEBOOK_CELL_PIECES.append(("md", "# 6. Target по H3"))
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''tg = target.groupby("h3_index", as_index=False).agg(
    target_rows=("h3_index", "size"),
    target_customers=("customer_id", pd.Series.nunique),
)
tg["y"] = 1

h3_features = h3_base.merge(agg, on="h3_index", how="left").merge(tg, on="h3_index", how="left")
h3_features["y"] = h3_features["y"].fillna(0).astype(int)
h3_features["target_rows"] = h3_features["target_rows"].fillna(0)
h3_features["target_customers"] = h3_features["target_customers"].fillna(0)

num_cols = h3_features.select_dtypes(include=[np.number]).columns
h3_features[num_cols] = h3_features[num_cols].fillna(0)
print(h3_features["y"].value_counts())
''',
    )
)

NOTEBOOK_CELL_PIECES.append(
    (
        "md",
        """# 7. Baseline-модель спроса

**Примечание:** `y=0` — ячейки не попали в `target`; модель **скоринговая**, не диагностическая.""",
    )
)

NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''feat_cols = [c for c in agg.columns if c != "h3_index"]
X = h3_features[feat_cols].fillna(0).astype(float)
y = h3_features["y"].astype(int)

if "atm_demand_proba" in h3_features.columns and h3_features["atm_demand_proba"].notna().any():
    print("Колонка atm_demand_proba уже есть — пропускаем обучение")
else:
    if y.nunique() < 2 or y.sum() < 5:
        print("Мало позитивов — вероятность по доле суммы")
        h3_features["atm_demand_proba"] = (
            h3_features["tx_sum_total"] / (h3_features["tx_sum_total"].max() + 1e-9)
        ).clip(0, 1)
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        clf = HistGradientBoostingClassifier(max_depth=6, random_state=42)
        clf.fit(X_train, y_train)
        h3_features["atm_demand_proba"] = clf.predict_proba(X)[:, 1]
        try:
            p = clf.predict_proba(X_test)[:, 1]
            print("ROC-AUC", roc_auc_score(y_test, p))
            print("PR-AUC", average_precision_score(y_test, p))
            print("R² (test): вероятность vs бинарный y", r2_score(y_test.astype(float), p))
        except Exception as e:
            print("метрики:", e)
''',
    )
)

NOTEBOOK_CELL_PIECES.append(
    (
        "md",
        """# 8. Bounding box

# 9. OpenStreetMap: **OSMnx** (Overpass) и резерв **OSM API 0.6**

В начале **следующей ячейки кода**: **`OSM_USE_DEMO = True`** — мгновенные тестовые точки без сети (проверка модели/карты); **`False`** — реальный OSM. Для ускорения: **`OSM_FACTORS_MODE`** (`"atm_only"` — один запрос; `"banks"`, `"light"`, `"full"`), **`OSM_ALLOW_READ_API_FALLBACK`** (резерв `/api/0.6/map` при сбое Overpass может занимать часы на большом bbox — по умолчанию выключен). Также: **`OSM_BBOX_MODE`**, **`OSM_FETCH_LIGHT`** (если режим `"inherit"`), кэш **`chk02_osm_gdfs.pkl`**, **`OSM_FORCE_DOWNLOAD`**.

1. Основной путь — пакет [**osmnx**](https://osmnx.readthedocs.io/): **`ox.features_from_bbox`** → **Overpass** (выборка по тегам и bbox).

2. Если Overpass с вашей сети недоступен (`Connection refused` и т.п.), для **точечных объектов (node)** включается запасной путь: официальный **чтение карты**  
   `GET https://api.openstreetmap.org/api/0.6/map?bbox=min_lon,min_lat,max_lon,max_lat`  
   ([документация](https://wiki.openstreetmap.org/wiki/API_v0.6#Retrieving_map_data_by_bounding_box:_GET_/api/0.6/map)).  
   При ответе «слишком большой bbox» bbox **автоматически дробится** (квадранты), между запросами — пауза (политика нагрузки на `api.openstreetmap.org`).

3. Важно: в **официальном** Read API у **`/map` нет параметра `q=`** для текстового поиска «ресторанов» — такие сценарии делают через **Nominatim** или **Overpass**. Эндпоинты с `PUT` для `changeset` — для редактирования карты, не для массовой аналитики.

4. Резерв `/map` возвращает **XML** в основном с **узлами**; сложные площадные объекты (часть зданий как `way`) могут попасть не полностью — по возможности снова включите VPN/другую сеть для Overpass.""",
    )
)
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''RAW_DIR = BASE / "external_data" / "raw"
PROC_DIR = BASE / "external_data" / "processed"
OUT_DIR = BASE / "outputs"
for d in (RAW_DIR, PROC_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

if ox is not None:
    try:
        ox.settings.use_cache = True
        ox.settings.cache_folder = str(BASE / "cache")
    except Exception as e:
        print("osmnx cache_folder:", e)
    try:
        ox.settings.log_console = False
    except Exception:
        pass
    try:
        if hasattr(ox.settings, "requests_timeout"):
            ox.settings.requests_timeout = 300
    except Exception:
        pass
    try:
        ox.settings.http_user_agent = "VTB-hackathon-osmnx/1.0 (OSMnx; educational use)"
    except Exception:
        pass
    try:
        print("OSMnx", getattr(ox, "__version__", "?"))
    except Exception:
        pass

# ========== OSM: область и нагрузка (при Connection refused / долгой загрузке уменьшайте) ==========
# "full"  — все H3 + большой отступ (~как раньше), тяжело для публичного Overpass.
# "tight" — все H3 + маленький отступ.
# "core"  — центральная часть охвата H3 (меньше площадь → быстрее и реже timeout).
OSM_BBOX_MODE = "core"
OSM_CORE_FRACTION = 0.5
OSM_BBOX_PAD_FULL = 0.03
OSM_BBOX_PAD_TIGHT = 0.008
# True — только ATM/банки/транзит/остановки (5 запросов); остальные слои пустые, скоринг упростится.
# Учитывается только если OSM_FACTORS_MODE == "inherit" (см. ниже).
OSM_FETCH_LIGHT = True
# 1 — по очереди (надёжнее); 2–3 — быстрее при стабильной сети.
OSM_MAX_WORKERS = 1
# True — без интернета: по 1–2 синтетические точки на слой (секунды). False — реальный Overpass/OSM (долго).
OSM_USE_DEMO = True
# Реальный OSM (OSM_USE_DEMO=False): сколько типов качать с Overpass.
# "inherit" — как раньше: при OSM_FETCH_LIGHT пять слоёв, иначе все.
# "atm_only" — один слой amenity=atm (минимум времени; остальные OSM-счётчики в скоринге будут 0).
# "banks" — atm + bank + bank_atm; "light" — пять слоёв; "full" — все теги из списка.
OSM_FACTORS_MODE = "atm_only"
# Если Overpass/osmnx не отдал слой: True — пробовать OSM Read API /map (может быть очень долго на большом bbox).
OSM_ALLOW_READ_API_FALLBACK = False

_lat0 = float(h3_features["center_lat"].min())
_lat1 = float(h3_features["center_lat"].max())
_lon0 = float(h3_features["center_lon"].min())
_lon1 = float(h3_features["center_lon"].max())
_lat_mid = (_lat0 + _lat1) / 2.0
_lon_mid = (_lon0 + _lon1) / 2.0

if OSM_BBOX_MODE == "full":
    p = OSM_BBOX_PAD_FULL
    north, south = _lat1 + p, _lat0 - p
    east, west = _lon1 + p, _lon0 - p
elif OSM_BBOX_MODE == "tight":
    p = OSM_BBOX_PAD_TIGHT
    north, south = _lat1 + p, _lat0 - p
    east, west = _lon1 + p, _lon0 - p
else:
    p = OSM_BBOX_PAD_TIGHT
    span_lat = max(_lat1 - _lat0, 0.001)
    span_lon = max(_lon1 - _lon0, 0.001)
    half_lat = max(0.012, OSM_CORE_FRACTION * span_lat / 2.0 + p)
    half_lon = max(0.012, OSM_CORE_FRACTION * span_lon / 2.0 + p)
    north = min(90.0, _lat_mid + half_lat)
    south = max(-90.0, _lat_mid - half_lat)
    east = min(180.0, _lon_mid + half_lon)
    west = max(-180.0, _lon_mid - half_lon)

print(
    "OSM настройки:",
    "bbox_mode=",
    OSM_BBOX_MODE,
    "core_frac=",
    OSM_CORE_FRACTION,
    "factors=",
    OSM_FACTORS_MODE,
    "read_api_fb=",
    OSM_ALLOW_READ_API_FALLBACK,
    "light=",
    OSM_FETCH_LIGHT,
    "workers=",
    OSM_MAX_WORKERS,
    "demo=",
    OSM_USE_DEMO,
)
print("bbox (N S E W)", north, south, east, west)

if OSM_USE_DEMO:
    from shapely.geometry import Point

    print("OSM_USE_DEMO=True — без Overpass/requests/определений load_osm_layer (секунды). Реальный OSM: OSM_USE_DEMO=False")
    _la = float(_lat_mid)
    _lo = float(_lon_mid)
    _dy = max(float(north - south) * 0.05, 0.004)
    _dx = max(float(east - west) * 0.05, 0.004)
    osm_atm = gpd.GeoDataFrame(
        [
            {"amenity": "atm", "name": "ВТБ демо", "geometry": Point(_lo + 0.15 * _dx, _la + 0.05 * _dy)},
            {"amenity": "atm", "name": "Сбер ATM демо", "geometry": Point(_lo - 0.2 * _dx, _la - 0.08 * _dy)},
        ],
        crs="EPSG:4326",
    )
    osm_bank = gpd.GeoDataFrame(
        [
            {"amenity": "bank", "brand": "ВТБ", "name": "ВТБ", "geometry": Point(_lo, _la + 0.12 * _dy)},
            {"amenity": "bank", "brand": "Сбербанк", "name": "Сбербанк", "geometry": Point(_lo - 0.18 * _dx, _la)},
        ],
        crs="EPSG:4326",
    )
    osm_bank_atm = gpd.GeoDataFrame(
        [{"amenity": "bank", "atm": "yes", "name": "ВТБ с ATM", "geometry": Point(_lo + 0.05 * _dx, _la)}],
        crs="EPSG:4326",
    )
    osm_transit = gpd.GeoDataFrame(
        [{"railway": "station", "public_transport": "station", "name": "Демо метро", "geometry": Point(_lo, _la - 0.1 * _dy)}],
        crs="EPSG:4326",
    )
    osm_mall = gpd.GeoDataFrame(
        [{"shop": "mall", "name": "Демо ТЦ", "geometry": Point(_lo + 0.22 * _dx, _la - 0.05 * _dy)}],
        crs="EPSG:4326",
    )
    osm_marketplace = gpd.GeoDataFrame(
        [{"amenity": "marketplace", "name": "Демо рынок", "geometry": Point(_lo - 0.12 * _dx, _la + 0.18 * _dy)}],
        crs="EPSG:4326",
    )
    osm_univ = gpd.GeoDataFrame(
        [{"amenity": "university", "name": "Демо ВУЗ", "geometry": Point(_lo - 0.22 * _dx, _la + 0.1 * _dy)}],
        crs="EPSG:4326",
    )
    osm_office = gpd.GeoDataFrame(
        [{"office": "yes", "building": "office", "name": "Демо офис", "geometry": Point(_lo + 0.1 * _dx, _la - 0.15 * _dy)}],
        crs="EPSG:4326",
    )
    osm_shops = gpd.GeoDataFrame(
        [{"shop": "supermarket", "name": "Демо супермаркет", "geometry": Point(_lo - 0.08 * _dx, _la + 0.2 * _dy)}],
        crs="EPSG:4326",
    )
    osm_bus = gpd.GeoDataFrame(
        [{"highway": "bus_stop", "name": "Демо остановка", "geometry": Point(_lo - 0.15 * _dx, _la - 0.12 * _dy)}],
        crs="EPSG:4326",
    )
else:
    import os as _os
    import pickle
    import threading
    import time as _time
    import xml.etree.ElementTree as ET

    import numpy as np
    import requests
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from shapely.geometry import Point

    # Overpass: несколько баз (osmnx добавляет /interpreter). RU-зеркало иногда доступно, когда DE — нет.
    _OVERPASS_BASES = [
        "https://overpass.openstreetmap.ru/cgi",
        "https://maps.mail.ru/osm/tools/overpass/api",
        "https://lz4.overpass-api.de/api",
        "https://overpass.kumi.systems/api",
        "https://overpass-api.de/api",
    ]
    _ox_mirror_lock = threading.Lock()


    def _set_overpass_base(base: str) -> None:
        s = ox.settings
        if hasattr(s, "overpass_url"):
            s.overpass_url = base
        elif hasattr(s, "overpass_endpoint"):
            s.overpass_endpoint = base


    def _node_tags_match(tags: dict, filt: dict) -> bool:
        for k, v in filt.items():
            if k not in tags:
                return False
            if v is True:
                continue
            if isinstance(v, list):
                if tags[k] not in [str(x) for x in v]:
                    return False
            else:
                if tags[k] != str(v):
                    return False
        return True


    def _node_matches_layer(layer_name: str, tags: dict, filt: dict) -> bool:
        if layer_name == "office":
            if tags.get("office") not in (None, "", "no"):
                return True
            return tags.get("building") in ("commercial", "office", "retail")
        if layer_name == "transit":
            r = tags.get("railway")
            if r in ("station", "subway_entrance"):
                return True
            pt = tags.get("public_transport")
            return pt in ("station", "platform", "stop_position")
        if layer_name == "bus":
            if tags.get("highway") == "bus_stop":
                return True
            pt = tags.get("public_transport")
            return pt in ("platform", "stop_position")
        return _node_tags_match(tags, filt)


    def _quad_fetch_osm_map_xml(w: float, s: float, e: float, n: float, depth: int = 0) -> list[str]:
        """OSM Read API 0.6: bbox = min_lon,min_lat,max_lon,max_lat. Рекурсия при слишком большой выборке."""
        bbox = f"{w},{s},{e},{n}"
        h = {"User-Agent": "VTB-hackathon-osm-read/1.0 (education; respects_usage_policy)"}
        r = requests.get(
            "https://api.openstreetmap.org/api/0.6/map",
            params={"bbox": bbox},
            headers=h,
            timeout=120,
        )
        if r.status_code == 200:
            return [r.text]
        if r.status_code in (400, 403, 509) and depth < 12 and (e - w) > 1e-6 and (n - s) > 1e-6:
            mid_lon = (w + e) / 2
            mid_lat = (s + n) / 2
            out = []
            for (ww, ee, ss, nn) in (
                (w, mid_lon, s, mid_lat),
                (mid_lon, e, s, mid_lat),
                (w, mid_lon, mid_lat, n),
                (mid_lon, e, mid_lat, n),
            ):
                out.extend(_quad_fetch_osm_map_xml(ww, ss, ee, nn, depth + 1))
                _time.sleep(1.05)
            return out
        raise RuntimeError(f"OSM /map HTTP {r.status_code}: {r.text[:500]}")


    def load_osm_layer_via_read_api(layer_name: str, filt: dict, north: float, south: float, east: float, west: float):
        """Резерв без Overpass: только OSM nodes из GET /api/0.6/map (XML)."""
        w, s, e, n = west, south, east, north
        try:
            xmls = _quad_fetch_osm_map_xml(w, s, e, n, 0)
        except Exception as ex:
            print(f"{layer_name}: OSM Read API /map:", ex)
            return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
        by_id = {}
        for x in xmls:
            root = ET.fromstring(x)
            for el in root:
                if el.tag != "node" or el.get("lat") is None:
                    continue
                oid = el.get("id")
                if oid is None:
                    continue
                tagd = {t.get("k"): t.get("v") for t in el.findall("tag") if t.get("k")}
                if not _node_matches_layer(layer_name, tagd, filt):
                    continue
                by_id[oid] = el
        if not by_id:
            print(f"{layer_name}: Read API — подходящих node не найдено")
            return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
        rows = []
        for oid, el in by_id.items():
            lat, lon = float(el.get("lat")), float(el.get("lon"))
            tagd = {t.get("k"): t.get("v") for t in el.findall("tag") if t.get("k")}
            row = {"osmid": int(oid), "lat": lat, "lon": lon, "geometry": Point(lon, lat)}
            for col in ("name", "brand", "operator", "network", "official_name", "amenity", "shop", "railway", "highway", "public_transport", "building", "office", "atm"):
                if col in tagd:
                    row[col] = tagd[col]
            rows.append(row)
        gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
        print(layer_name, gdf.shape, "| OSM API 0.6 /map (nodes, резерв)")
        return gdf


    def load_osm_layer(layer_name, tags, north, south, east, west):
        if ox is None:
            if OSM_ALLOW_READ_API_FALLBACK:
                print(f"osmnx недоступен — слой {layer_name}: пробуем только OSM Read API...")
                return load_osm_layer_via_read_api(layer_name, tags, north, south, east, west)
            print(f"osmnx недоступен — слой {layer_name}: пусто (OSM_ALLOW_READ_API_FALLBACK=False)")
            return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")

        def _fetch_bbox(n, s, e, w):
            last_err = None
            for base in _OVERPASS_BASES:
                with _ox_mirror_lock:
                    try:
                        _set_overpass_base(base)
                        try:
                            g = ox.features_from_bbox(n, s, e, w, tags)
                        except TypeError:
                            g = ox.features_from_bbox((n, s, e, w), tags)
                        g = g.reset_index()
                        g = g.set_crs("EPSG:4326", allow_override=True)
                        print(layer_name, g.shape, "| OSMnx → Overpass:", base)
                        return g
                    except Exception as ex:
                        last_err = ex
                        print(f"{layer_name}: зеркало ({base}): {ex}")
                _time.sleep(0.5)
            raise last_err if last_err else RuntimeError("Overpass: нет ответа")

        try:
            return _fetch_bbox(north, south, east, west)
        except Exception as e0:
            print(f"{layer_name}: полный bbox не удался ({e0!s}); OSMnx — сетка 2×2...")
            parts = []
            lat_e = np.linspace(south, north, 3)
            lon_e = np.linspace(west, east, 3)
            for i in range(2):
                for j in range(2):
                    sn, ss = float(lat_e[i + 1]), float(lat_e[i])
                    ee, ww = float(lon_e[j + 1]), float(lon_e[j])
                    try:
                        g = _fetch_bbox(sn, ss, ee, ww)
                        if len(g) > 0:
                            parts.append(g)
                    except Exception as te:
                        print(f"{layer_name}: тайл i={i} j={j}:", te)
            if not parts:
                if OSM_ALLOW_READ_API_FALLBACK:
                    print(f"{layer_name}: Overpass недоступен — резерв OSM API 0.6 /map (только nodes)...")
                    return load_osm_layer_via_read_api(layer_name, tags, north, south, east, west)
                print(f"{layer_name}: Overpass недоступен — пустой слой (OSM_ALLOW_READ_API_FALLBACK=False)")
                return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
            out = pd.concat(parts, axis=0, ignore_index=True)
            key_cols = [c for c in ("element", "osmid", "osm_type") if c in out.columns]
            if key_cols:
                out = out.drop_duplicates(subset=key_cols, keep="first")
            print(layer_name, out.shape, "| OSMnx: объединено тайлов", len(parts))
            return out


    OSM_CACHE = OUT_DIR / "chk02_osm_gdfs.pkl"
    # True: если в chk02_osm_gdfs.pkl все слои пустые (были сбои сети), файл удаляется и загрузка повторяется (в т.ч. резерв OSM 0.6 /map).
    OSM_REFRESH_IF_CACHE_EMPTY = True
    # True — всегда игнорировать pkl и качать заново (удобно после смены OSM_BBOX_MODE / сети).
    OSM_FORCE_DOWNLOAD = False

    _LAYER_DEFS_FULL = [
        ("atm", {"amenity": "atm"}),
        ("bank", {"amenity": "bank"}),
        ("bank_atm", {"amenity": "bank", "atm": "yes"}),
        (
            "transit",
            {"railway": ["station", "subway_entrance"], "public_transport": ["station", "platform", "stop_position"]},
        ),
        ("mall", {"shop": "mall"}),
        ("marketplace", {"amenity": "marketplace"}),
        ("univ", {"amenity": ["university", "college"]}),
        ("office", {"office": True, "building": ["commercial", "office"]}),
        ("shops", {"shop": ["supermarket", "convenience", "department_store", "kiosk"]}),
        ("bus", {"highway": "bus_stop", "public_transport": ["platform", "stop_position"]}),
    ]
    _ALL_OSM_KEYS = tuple(x[0] for x in _LAYER_DEFS_FULL)
    _osm_light_ids = frozenset({"atm", "bank", "bank_atm", "transit", "bus"})
    _OSM_FACTORS_PRESETS = {
        "inherit": None,
        "atm_only": ("atm",),
        "banks": ("atm", "bank", "bank_atm"),
        "light": ("atm", "bank", "bank_atm", "transit", "bus"),
        "full": "__ALL__",
    }
    if OSM_FACTORS_MODE not in _OSM_FACTORS_PRESETS:
        raise ValueError(f"OSM_FACTORS_MODE={OSM_FACTORS_MODE!r} не известен; допустимо: {sorted(_OSM_FACTORS_PRESETS)}")
    _preset = _OSM_FACTORS_PRESETS[OSM_FACTORS_MODE]
    if _preset == "__ALL__":
        _layer_defs = list(_LAYER_DEFS_FULL)
    elif _preset is None:
        _layer_defs = [x for x in _LAYER_DEFS_FULL if (not OSM_FETCH_LIGHT or x[0] in _osm_light_ids)]
        if OSM_FETCH_LIGHT:
            print("OSM_FETCH_LIGHT+inherit: слоёв", len(_layer_defs), [x[0] for x in _layer_defs])
    else:
        _want = frozenset(_preset)
        _layer_defs = [x for x in _LAYER_DEFS_FULL if x[0] in _want]
    print(
        "OSM_FACTORS_MODE=",
        repr(OSM_FACTORS_MODE),
        "→",
        len(_layer_defs),
        "запрос(ов) Overpass:",
        [x[0] for x in _layer_defs],
        "| прочие ключи в pkl останутся пустыми GeoDataFrame",
    )

    _workers = max(1, min(int(OSM_MAX_WORKERS), 4))

    _pack = None
    if OSM_FORCE_DOWNLOAD and OSM_CACHE.exists():
        try:
            OSM_CACHE.unlink()
            print("OSM_FORCE_DOWNLOAD: удалён кэш", OSM_CACHE)
        except Exception as _e:
            print("OSM_FORCE_DOWNLOAD: не удалось удалить кэш:", _e)

    if OSM_CACHE.exists():
        try:
            with open(OSM_CACHE, "rb") as f:
                _pack = pickle.load(f)
            _total_rows = sum(len(v) for v in _pack.values() if isinstance(v, gpd.GeoDataFrame))
            if _total_rows == 0 and OSM_REFRESH_IF_CACHE_EMPTY:
                print("Кэш OSM без данных (0 строк) — удаляем и перекачиваем:", OSM_CACHE.resolve())
                try:
                    OSM_CACHE.unlink()
                except Exception as _e:
                    print("Не удалось удалить пустой кэш:", _e)
                _pack = None
            else:
                print("Загрузка OSM-слоёв из кэша:", OSM_CACHE, "| всего строк:", _total_rows)
        except Exception as _e:
            print("Кэш OSM битый, перекачка:", _e)
            _pack = None
            try:
                OSM_CACHE.unlink()
            except Exception:
                pass

    if _pack is not None:
        osm_atm = _pack["atm"]
        osm_bank = _pack["bank"]
        osm_bank_atm = _pack["bank_atm"]
        osm_transit = _pack["transit"]
        osm_mall = _pack["mall"]
        osm_marketplace = _pack["marketplace"]
        osm_univ = _pack["univ"]
        osm_office = _pack["office"]
        osm_shops = _pack["shops"]
        osm_bus = _pack["bus"]
    else:

        def _fetch_one(args):
            name, tags = args
            return name, load_osm_layer(name, tags, north, south, east, west)

        _pack = {}
        print(f"Скачивание OSM слоёв (параллельно до {_workers} потоков)...")
        with ThreadPoolExecutor(max_workers=_workers) as ex:
            futs = [ex.submit(_fetch_one, item) for item in _layer_defs]
            for fut in as_completed(futs):
                k, gdf = fut.result()
                _pack[k] = gdf
        _empty_osm = lambda: gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
        for _k in _ALL_OSM_KEYS:
            if _k not in _pack:
                _pack[_k] = _empty_osm()
        try:
            with open(OSM_CACHE, "wb") as f:
                pickle.dump(_pack, f, protocol=4)
            print("OSM закэширован:", OSM_CACHE)
        except Exception as e:
            print("Не удалось записать кэш OSM:", e)

        osm_atm = _pack["atm"]
        osm_bank = _pack["bank"]
        osm_bank_atm = _pack["bank_atm"]
        osm_transit = _pack["transit"]
        osm_mall = _pack["mall"]
        osm_marketplace = _pack["marketplace"]
        osm_univ = _pack["univ"]
        osm_office = _pack["office"]
        osm_shops = _pack["shops"]
        osm_bus = _pack["bus"]
''',
    )
)

NOTEBOOK_CELL_PIECES.append(("md", "# 10. OSM → точки"))
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''def geometry_to_point(gdf):
    if gdf is None or len(gdf) == 0:
        return gpd.GeoDataFrame(columns=["lat", "lon", "geometry"], geometry="geometry", crs="EPSG:4326")
    g = gdf.copy()
    g = g[g.geometry.notna()]
    pts = g.geometry.apply(
        lambda geom: geom if geom.geom_type == "Point" else geom.representative_point()
    )
    lat = pts.apply(lambda p: float(p.y))
    lon = pts.apply(lambda p: float(p.x))
    crs = g.crs if g.crs is not None else "EPSG:4326"
    out = gpd.GeoDataFrame({"lat": lat, "lon": lon}, geometry=pts.values, crs=crs)
    return out[["lat", "lon", "geometry"]]


pts_atm = geometry_to_point(osm_atm)
pts_bank = geometry_to_point(osm_bank)
pts_bank_atm = geometry_to_point(osm_bank_atm)
pts_transit = geometry_to_point(osm_transit)
pts_mall = geometry_to_point(osm_mall)
pts_market = geometry_to_point(osm_marketplace)
pts_univ = geometry_to_point(osm_univ)
pts_office = geometry_to_point(osm_office)
pts_shops = geometry_to_point(osm_shops)
pts_bus = geometry_to_point(osm_bus)
''',
    )
)

NOTEBOOK_CELL_PIECES.append(("md", "# 11. Классификация ВТБ / конкуренты\n\nЛогика в **`scripts/nb02_classify_points.py`** — ячейка ниже подгружает файл с диска, чтобы не оставалась старая версия функции в памяти Jupyter."))
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''# Подгрузка с диска (обходит «залипшую» старую classify_points в ядре).
_path = BASE / "scripts" / "nb02_classify_points.py"
if not _path.is_file():
    raise FileNotFoundError(
        "Нет " + str(_path.resolve()) + " — откройте ноутбук из корня проекта (рядом с папкой scripts/)."
    )
_ns = {"pd": pd, "np": np}
exec(compile(_path.read_text(encoding="utf-8"), str(_path), "exec"), _ns)
TEXT_COLS = _ns["TEXT_COLS"]
row_text = _ns["row_text"]
classify_points = _ns["classify_points"]

vtb_atm_p, comp_atm_p, unk_atm_p, _, _, _ = classify_points(pts_atm, osm_atm)
vb_a2, cb_a2, ub_a2, _, _, _ = classify_points(pts_bank_atm, osm_bank_atm)
vtb_atm_p = pd.concat([vtb_atm_p, vb_a2], ignore_index=True)
comp_atm_p = pd.concat([comp_atm_p, cb_a2], ignore_index=True)
unk_atm_p = pd.concat([unk_atm_p, ub_a2], ignore_index=True)

_, _, _, vtb_branch_p, comp_branch_p, unk_branch_p = classify_points(pts_bank, osm_bank)
print("VTB ATM pts", len(vtb_atm_p), "competitor ATM pts", len(comp_atm_p))
''',
    )
)

NOTEBOOK_CELL_PIECES.append(("md", "# 12. Локальные внешние файлы + извлечение lat/lon"))
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''FILES = {
    "non_stationary_trade": ["non_stationary_trade.csv"],
    "weekend_fairs": ["weekend_fairs.csv"],
    "retail_markets": ["retail_markets.csv"],
    "metro_stations": ["metro_stations.csv"],
    "metro_passenger_flow": ["metro_passenger_flow.csv"],
    "districts_population": ["districts_population.csv"],
    "district_boundaries": ["district_boundaries.geojson", "district_boundaries.json"],
}

loaded = {}


def try_read_local(name, rel_names):
    for rn in rel_names:
        p = RAW_DIR / rn
        if p.exists():
            try:
                if p.suffix == ".csv":
                    return pd.read_csv(p), str(p)
                if p.suffix == ".json":
                    return pd.read_json(p), str(p)
                if p.suffix == ".geojson":
                    return gpd.read_file(p), str(p)
            except Exception as e:
                print(name, "read err", e)
    print(f"[{name}] Источник не найден в external_data/raw/. Скачайте с data.mos.ru при необходимости.")
    return pd.DataFrame(), None


def extract_lat_lon_from_any_df(df):
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["lat", "lon"])
    if isinstance(df, gpd.GeoDataFrame) and "geometry" in df.columns and df.geometry.notna().any():
        g = df.copy()
        g["__pt"] = g.geometry.representative_point()
        return pd.DataFrame({"lat": g["__pt"].y, "lon": g["__pt"].x})
    col_lat = col_lon = None
    for c in df.columns:
        cl = str(c).lower()
        if cl in ("lat", "latitude", "latitude_wgs84", "широта"):
            col_lat = c
        if cl in ("lon", "lng", "longitude", "longitude_wgs84", "долгота"):
            col_lon = c
    if col_lat and col_lon:
        out = df[[col_lat, col_lon]].rename(columns={col_lat: "lat", col_lon: "lon"})
        return out.apply(pd.to_numeric, errors="coerce").dropna()
    for c in df.columns:
        if str(c).lower() in ("geodata", "geojson"):
            rows = []
            for v in df[c].dropna():
                try:
                    o = json.loads(v) if isinstance(v, str) else v
                    if isinstance(o, dict) and "coordinates" in o:
                        coords = o["coordinates"]
                        if isinstance(coords[0], (list, tuple)) and len(coords[0]) == 2:
                            rows.append((float(coords[0][1]), float(coords[0][0])))
                except Exception:
                    continue
            if rows:
                return pd.DataFrame(rows, columns=["lat", "lon"])
    return pd.DataFrame(columns=["lat", "lon"])


for key, names in FILES.items():
    df, src = try_read_local(key, names)
    loaded[key] = (df, src)
    if src:
        print(key, "OK", src)
''',
    )
)

NOTEBOOK_CELL_PIECES.append(("md", "# 13. H3-агрегаты внешних точек"))
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''idx = h3_features["h3_index"].astype(str)


def counts_from_points(pts: gpd.GeoDataFrame, name: str) -> pd.Series:
    if pts is None or len(pts) == 0:
        return pd.Series(0, index=idx.values)
    hx = pts.apply(lambda r: latlng_to_cell(float(r["lat"]), float(r["lon"]), RES), axis=1)
    vc = hx.value_counts()
    return vc.reindex(idx.values, fill_value=0).astype(int).rename(name)


ext = pd.DataFrame({"h3_index": idx.values})
ext["vtb_atm_count"] = counts_from_points(vtb_atm_p, "vtb_atm_count").values
ext["competitor_atm_count"] = counts_from_points(comp_atm_p, "c").values
ext["unknown_atm_count"] = counts_from_points(unk_atm_p, "u").values
ext["vtb_branch_count"] = counts_from_points(vtb_branch_p, "vb").values
ext["competitor_branch_count"] = counts_from_points(comp_branch_p, "cb").values
ext["unknown_bank_count"] = counts_from_points(unk_branch_p, "ub").values
ext["metro_count"] = counts_from_points(pts_transit, "m").values
ext["transport_stop_count"] = counts_from_points(pts_bus, "b").values
ext["mall_count"] = counts_from_points(pts_mall, "ml").values
ext["osm_market_count"] = counts_from_points(pts_market, "mk").values
ext["university_count"] = counts_from_points(pts_univ, "un").values
ext["office_count"] = counts_from_points(pts_office, "of").values
ext["supermarket_count"] = counts_from_points(pts_shops, "sp").values
ext["convenience_count"] = 0
ext["kiosk_count"] = 0

for col in [
    "retail_market_count",
    "weekend_fair_count",
    "non_stationary_trade_count",
    "metro_station_datamos_count",
]:
    ext[col] = 0

for key, col_out in [
    ("retail_markets", "retail_market_count"),
    ("weekend_fairs", "weekend_fair_count"),
    ("non_stationary_trade", "non_stationary_trade_count"),
    ("metro_stations", "metro_station_datamos_count"),
]:
    df, _ = loaded.get(key, (pd.DataFrame(), None))
    ll = extract_lat_lon_from_any_df(df)
    if len(ll):
        gtmp = gpd.GeoDataFrame(ll, geometry=gpd.points_from_xy(ll["lon"], ll["lat"]), crs="EPSG:4326")
        ext[col_out] = counts_from_points(gtmp, col_out).values

ext["total_poi_count"] = (
    ext["metro_count"]
    + ext["mall_count"]
    + ext["office_count"]
    + ext["university_count"]
    + ext["supermarket_count"]
    + ext["osm_market_count"]
    + ext["retail_market_count"]
    + ext["weekend_fair_count"]
    + ext["non_stationary_trade_count"]
)

external_features_by_h3 = ext.fillna(0)
print(external_features_by_h3.head())
''',
    )
)

NOTEBOOK_CELL_PIECES.append(("md", "# 14. Пассажиропоток метро\n\n# 15. Население"))
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''flow_df, _ = loaded.get("metro_passenger_flow", (pd.DataFrame(), None))
stations_df, _ = loaded.get("metro_stations", (pd.DataFrame(), None))
ext2 = external_features_by_h3.copy()

ext2["metro_passenger_flow_sum"] = ext2["metro_count"]
ext2["metro_passenger_flow_mean"] = ext2["metro_count"]
ext2["metro_passenger_flow_max"] = ext2["metro_count"]

if len(flow_df) and len(stations_df):
    st_ll = extract_lat_lon_from_any_df(stations_df)
    if len(st_ll) and "name" in stations_df.columns:
        st_ll = st_ll.reset_index(drop=True)
        name_col = "name" if "name" in stations_df.columns else stations_df.columns[0]
        st_ll["st_name"] = stations_df[name_col].astype(str).str.lower()
        st_ll["st_name"] = (
            st_ll["st_name"].str.replace("станция", "", regex=False).str.replace("метро", "", regex=False).str.strip()
        )
        num_cols = [c for c in flow_df.columns if flow_df[c].dtype != object][:3]
        if num_cols:
            fc = flow_df.copy()
            name_f = [c for c in fc.columns if fc[c].dtype == object][0]
            fc["_n"] = fc[name_f].astype(str).str.lower().str.replace("станция", "", regex=False).str.strip()
            merged = st_ll.merge(fc, left_on="st_name", right_on="_n", how="left")
            gtmp = gpd.GeoDataFrame(merged, geometry=gpd.points_from_xy(merged["lon"], merged["lat"]), crs="EPSG:4326")
            hxs = gtmp.apply(lambda r: latlng_to_cell(float(r["lat"]), float(r["lon"]), RES), axis=1)
            val = pd.to_numeric(merged[num_cols[0]], errors="coerce").fillna(0)
            tmp = pd.DataFrame({"h3": hxs, "v": val})
            agg_flow = tmp.groupby("h3")["v"].agg(["sum", "mean", "max"]).reindex(idx.values).fillna(0)
            ext2["metro_passenger_flow_sum"] = agg_flow["sum"].values
            ext2["metro_passenger_flow_mean"] = agg_flow["mean"].values
            ext2["metro_passenger_flow_max"] = agg_flow["max"].values

pop_df, _ = loaded.get("districts_population", (pd.DataFrame(), None))
bound_gdf, _ = loaded.get("district_boundaries", (gpd.GeoDataFrame(), None))
ext2["population_count"] = 0
ext2["population_density"] = 0
if len(pop_df) and bound_gdf is not None and len(bound_gdf):
    try:
        b = bound_gdf.to_crs(4326) if bound_gdf.crs else bound_gdf.set_crs(4326)
        pts = gpd.GeoDataFrame(
            h3_features[["h3_index", "center_lat", "center_lon"]],
            geometry=gpd.points_from_xy(h3_features["center_lon"], h3_features["center_lat"]),
            crs="EPSG:4326",
        )
        j = gpd.sjoin(pts, b, how="left", predicate="within")
        ext2["population_count"] = 0
    except Exception as e:
        print("population join skipped", e)

external_features_by_h3 = ext2.fillna(0)
''',
    )
)

NOTEBOOK_CELL_PIECES.append(
    (
        "md",
        """# 16. Расстояния (great-circle / haversine)

Мы не используем евклидово расстояние по координатам, потому что широта и долгота не являются плоской метрической системой. Для массового расчета используется great-circle distance через haversine. Это позволяет получить расстояние в метрах по поверхности Земли.""",
    )
)

NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''EARTH_RADIUS_M = 6371008.8


def nearest_distance_haversine(source_df, target_df, sla="center_lat", slo="center_lon", tla="lat", tlo="lon"):
    if target_df is None or len(target_df) == 0:
        return np.full(len(source_df), np.nan)
    s = np.radians(source_df[[sla, slo]].astype(float).values)
    t = np.radians(target_df[[tla, tlo]].astype(float).values)
    tree = BallTree(t, metric="haversine")
    d, _ = tree.query(s, k=1)
    return (d[:, 0] * EARTH_RADIUS_M).astype(float)


def df_points(g):
    if g is None or len(g) == 0:
        return None
    return pd.DataFrame({"lat": g["lat"].values, "lon": g["lon"].values})

src = h3_features
h3_features["dist_to_nearest_vtb_atm_m"] = nearest_distance_haversine(src, df_points(vtb_atm_p))
h3_features["dist_to_nearest_competitor_atm_m"] = nearest_distance_haversine(src, df_points(comp_atm_p))
h3_features["dist_to_nearest_unknown_atm_m"] = nearest_distance_haversine(src, df_points(unk_atm_p))
h3_features["dist_to_nearest_vtb_branch_m"] = nearest_distance_haversine(src, df_points(vtb_branch_p))
h3_features["dist_to_nearest_competitor_branch_m"] = nearest_distance_haversine(src, df_points(comp_branch_p))
h3_features["dist_to_nearest_metro_m"] = nearest_distance_haversine(src, df_points(pts_transit))
h3_features["dist_to_nearest_transport_stop_m"] = nearest_distance_haversine(src, df_points(pts_bus))
h3_features["dist_to_nearest_mall_m"] = nearest_distance_haversine(src, df_points(pts_mall))
h3_features["dist_to_nearest_office_m"] = nearest_distance_haversine(src, df_points(pts_office))
h3_features["dist_to_nearest_university_m"] = nearest_distance_haversine(src, df_points(pts_univ))
h3_features["dist_to_nearest_retail_market_m"] = np.nan
h3_features["dist_to_nearest_weekend_fair_m"] = np.nan
h3_features["dist_to_nearest_non_stationary_trade_m"] = np.nan

for key, col in [
    ("retail_markets", "dist_to_nearest_retail_market_m"),
    ("weekend_fairs", "dist_to_nearest_weekend_fair_m"),
    ("non_stationary_trade", "dist_to_nearest_non_stationary_trade_m"),
]:
    df, _ = loaded.get(key, (pd.DataFrame(), None))
    ll = extract_lat_lon_from_any_df(df)
    if len(ll):
        h3_features[col] = nearest_distance_haversine(src, ll.rename(columns={"lat": "lat", "lon": "lon"}))

fill_max = lambda s: s.fillna(s.max() if s.notna().any() else 0.0)
for c in [
    "dist_to_nearest_vtb_atm_m",
    "dist_to_nearest_vtb_branch_m",
]:
    h3_features[c] = fill_max(h3_features[c])
for c in [
    "dist_to_nearest_competitor_atm_m",
    "dist_to_nearest_competitor_branch_m",
]:
    h3_features[c] = h3_features[c].fillna(h3_features[c].max() if h3_features[c].notna().any() else 0.0)
for c in h3_features.columns:
    if c.startswith("dist_to_nearest_"):
        h3_features[c] = h3_features[c].fillna(h3_features[c].max() if h3_features[c].notna().any() else 0.0)
''',
    )
)

NOTEBOOK_CELL_PIECES.append(
    (
        "md",
        """# 17–19. Объединение, нормализация, скоринг

- **demand_score** — транзакционный спрос.
- **traffic_score** — метро, остановки, пассажиропоток.
- **population_score** — население (если есть).
- **cash_context_score** — рынки, ярмарки, НТО, магазины.
- **coverage_gap_score** — слабое покрытие ВТБ.
- **competition_pressure** — конкуренты.
- **cost_proxy** — «дорогой» контекст (не аренда).""",
    )
)

NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''h3_features_enriched = h3_features.merge(external_features_by_h3, on="h3_index", how="left")
num_cols2 = h3_features_enriched.select_dtypes(include=[np.number]).columns
h3_features_enriched[num_cols2] = h3_features_enriched[num_cols2].fillna(0)


def minmax_norm(s):
    s = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() == 0:
        return pd.Series(0, index=s.index)
    lo, hi = float(s.min()), float(s.max())
    if hi <= lo:
        return pd.Series(0, index=s.index)
    return (s - lo) / (hi - lo)


def n(col):
    return minmax_norm(h3_features_enriched[col])


h3_features_enriched["demand_score"] = (
    0.40 * n("atm_demand_proba")
    + 0.20 * n("tx_sum_total")
    + 0.15 * n("tx_count_total")
    + 0.15 * n("unique_customers")
    + 0.10 * n("target_customers")
)
h3_features_enriched["traffic_score"] = (
    0.30 * n("metro_passenger_flow_sum")
    + 0.20 * n("metro_count")
    + 0.15 * n("transport_stop_count")
    + 0.15 * n("mall_count")
    + 0.10 * n("office_count")
    + 0.10 * n("university_count")
)
h3_features_enriched["population_score"] = 0.70 * n("population_count") + 0.30 * n("population_density")
h3_features_enriched["cash_context_score"] = (
    0.30 * n("retail_market_count")
    + 0.25 * n("weekend_fair_count")
    + 0.20 * n("non_stationary_trade_count")
    + 0.15 * n("supermarket_count")
    + 0.10 * n("osm_market_count")
)
h3_features_enriched["coverage_gap_score"] = (
    0.50 * n("dist_to_nearest_vtb_atm_m")
    + 0.30 * (1 - n("vtb_atm_count"))
    + 0.20 * n("dist_to_nearest_vtb_branch_m")
)
h3_features_enriched["competition_pressure"] = (
    0.50 * n("competitor_atm_count")
    + 0.30 * (1 - n("dist_to_nearest_competitor_atm_m"))
    + 0.20 * n("competitor_branch_count")
)
h3_features_enriched["cost_proxy"] = (
    0.40 * n("mall_count") + 0.25 * n("office_count") + 0.20 * n("metro_count") + 0.15 * n("retail_market_count")
)
h3_features_enriched["final_score"] = (
    0.30 * h3_features_enriched["demand_score"]
    + 0.20 * h3_features_enriched["traffic_score"]
    + 0.15 * h3_features_enriched["population_score"]
    + 0.15 * h3_features_enriched["cash_context_score"]
    + 0.15 * h3_features_enriched["coverage_gap_score"]
    - 0.10 * h3_features_enriched["competition_pressure"]
    - 0.05 * h3_features_enriched["cost_proxy"]
)
''',
    )
)

NOTEBOOK_CELL_PIECES.append(
    (
        "md",
        """### 19b. Модели по внешним / гео-факторам (после OSM)

- **Классификатор:** те же метки `y` (ячейка есть в `target`), признаки — только счётчики POI/конкурентов, пассажиропоток/население (если есть), расстояния `dist_to_nearest_*` — без транзакционных агрегатов из §5.
- **Регрессор:** цель `log1p(tx_sum_total)` по тем же признакам — здесь **R²** — классическая метрика качества регрессии.

Метрика **R²** у baseline в §7 считается между `y` и предсказанной вероятностью (для бинарной задачи это вспомогательная шкала, не замена ROC-AUC).""",
    )
)

NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''_fac_pred_cols = [
    "vtb_atm_count",
    "competitor_atm_count",
    "unknown_atm_count",
    "vtb_branch_count",
    "competitor_branch_count",
    "unknown_bank_count",
    "metro_count",
    "transport_stop_count",
    "mall_count",
    "osm_market_count",
    "university_count",
    "office_count",
    "supermarket_count",
    "convenience_count",
    "kiosk_count",
    "retail_market_count",
    "weekend_fair_count",
    "non_stationary_trade_count",
    "metro_station_datamos_count",
    "metro_passenger_flow_sum",
    "metro_passenger_flow_mean",
    "metro_passenger_flow_max",
    "population_count",
    "population_density",
    "total_poi_count",
]
_fac_pred_cols += [c for c in h3_features_enriched.columns if str(c).startswith("dist_to_nearest_")]
_fac_pred_cols = sorted(set(c for c in _fac_pred_cols if c in h3_features_enriched.columns))

X_geo = h3_features_enriched[_fac_pred_cols].fillna(0).astype(float)
y_geo = h3_features_enriched["y"].astype(int)

if y_geo.nunique() >= 2 and int(y_geo.sum()) >= 5 and len(_fac_pred_cols) > 0:
    Xg_tr, Xg_te, yg_tr, yg_te = train_test_split(
        X_geo, y_geo, test_size=0.25, random_state=43, stratify=y_geo
    )
    clf_geo = HistGradientBoostingClassifier(max_depth=5, random_state=43)
    clf_geo.fit(Xg_tr, yg_tr)
    pg = clf_geo.predict_proba(Xg_te)[:, 1]
    print("--- Классификатор: внешние/гео факторы → y (в target) ---")
    print("признаков:", len(_fac_pred_cols))
    print("ROC-AUC (test)", roc_auc_score(yg_te, pg))
    print("PR-AUC (test)", average_precision_score(yg_te, pg))
    print("R² prob vs y (test)", r2_score(yg_te.astype(float), pg))
    h3_features_enriched["y_proba_from_geo_factors"] = clf_geo.predict_proba(X_geo)[:, 1]
else:
    print("Пропуск geo-классификатора: мало классов/позитивов или нет колонок факторов")

if len(_fac_pred_cols) > 0 and "tx_sum_total" in h3_features_enriched.columns:
    y_vol = np.log1p(h3_features_enriched["tx_sum_total"].clip(lower=0).astype(float))
    Xv_tr, Xv_te, yv_tr, yv_te = train_test_split(X_geo, y_vol, test_size=0.25, random_state=44)
    reg_geo = HistGradientBoostingRegressor(max_depth=5, random_state=44)
    reg_geo.fit(Xv_tr, yv_tr)
    pv_te = reg_geo.predict(Xv_te)
    pv_tr = reg_geo.predict(Xv_tr)
    print("--- Регрессор: внешние/гео → log1p(сумма транзакций по ячейке) ---")
    print("R² test", r2_score(yv_te, pv_te))
    print("R² train", r2_score(yv_tr, pv_tr))
else:
    print("Пропуск geo-регрессора: нет tx_sum_total или признаков")
''',
    )
)

NOTEBOOK_CELL_PIECES.append(("md", "# 20. Top-50 кандидатов"))
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''cand = h3_features_enriched.loc[
    (h3_features_enriched["vtb_atm_count"] <= 0) & h3_features_enriched["final_score"].notna()
].sort_values("final_score", ascending=False)

cols_top = [
    "h3_index",
    "center_lat",
    "center_lon",
    "final_score",
    "demand_score",
    "traffic_score",
    "population_score",
    "cash_context_score",
    "coverage_gap_score",
    "competition_pressure",
    "cost_proxy",
    "atm_demand_proba",
    "tx_sum_total",
    "tx_count_total",
    "unique_customers",
    "target_customers",
    "vtb_atm_count",
    "competitor_atm_count",
    "vtb_branch_count",
    "competitor_branch_count",
    "metro_count",
    "metro_passenger_flow_sum",
    "mall_count",
    "office_count",
    "university_count",
    "retail_market_count",
    "weekend_fair_count",
    "non_stationary_trade_count",
    "population_count",
    "population_density",
    "dist_to_nearest_vtb_atm_m",
    "dist_to_nearest_competitor_atm_m",
    "dist_to_nearest_metro_m",
    "dist_to_nearest_mall_m",
]
cols_top = [c for c in cols_top if c in cand.columns]

top50 = cand[cols_top].head(50).reset_index(drop=True)
top50.insert(0, "rank", range(1, len(top50) + 1))

qd = cand["demand_score"].quantile(0.75)
qt = cand["traffic_score"].quantile(0.75)
qc = cand["cash_context_score"].quantile(0.75)
qg = cand["coverage_gap_score"].quantile(0.75)
qp = cand["competition_pressure"].quantile(0.25)


def explain_row(r):
    parts = []
    if r["demand_score"] >= qd:
        parts.append("высокий транзакционный спрос")
    if r["traffic_score"] >= qt:
        parts.append("сильный транспортный/торговый трафик")
    if r["cash_context_score"] >= qc:
        parts.append("рынки/ярмарки/НТО или розница")
    if r["coverage_gap_score"] >= qg:
        parts.append("слабое покрытие ВТБ")
    if r["competition_pressure"] <= qp:
        parts.append("умеренное давление конкурентов")
    if not parts:
        parts.append("сбалансированный профиль")
    return ", ".join(parts) + "."


top50["explanation"] = top50.apply(explain_row, axis=1)
display(top50.head(10))
''',
    )
)

NOTEBOOK_CELL_PIECES.append(("md", "# 21. Многослойная Folium-карта"))
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''import html as html_module

polys = []
tip_fields = [
    "h3_index",
    "final_score",
    "demand_score",
    "traffic_score",
    "population_score",
    "cash_context_score",
    "coverage_gap_score",
    "competition_pressure",
    "cost_proxy",
    "tx_sum_total",
    "tx_count_total",
    "unique_customers",
    "target_customers",
    "vtb_atm_count",
    "competitor_atm_count",
    "metro_count",
    "mall_count",
    "retail_market_count",
    "weekend_fair_count",
    "non_stationary_trade_count",
    "dist_to_nearest_vtb_atm_m",
    "dist_to_nearest_competitor_atm_m",
]
for _, r in h3_features_enriched.iterrows():
    hx = r["h3_index"]
    ring = [(float(lo), float(la)) for la, lo in cell_to_boundary(hx)]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    props = {}
    for k in tip_fields:
        if k in r.index:
            v = r[k]
            if pd.isna(v):
                props[k] = None
            elif isinstance(v, (float, np.floating, int, np.integer)):
                props[k] = float(v)
            else:
                props[k] = str(v)
    polys.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": props})

fc = {"type": "FeatureCollection", "features": polys}
mean_lat = float(h3_features_enriched["center_lat"].mean())
mean_lon = float(h3_features_enriched["center_lon"].mean())
m = folium.Map(location=[mean_lat, mean_lon], zoom_start=10, tiles="cartodbpositron", control_scale=True)

score_layers = [
    ("01 Итоговый скоринг", "final_score"),
    ("02 Спрос: demand_score", "demand_score"),
    ("03 Вероятность банкоматной активности", "atm_demand_proba"),
    ("04 Транзакционная сумма", "tx_sum_total"),
    ("05 Количество клиентов", "unique_customers"),
    ("06 Трафик: traffic_score", "traffic_score"),
    ("07 Население: population_score", "population_score"),
    ("08 Наличный контекст: cash_context_score", "cash_context_score"),
    ("09 Недостаток покрытия ВТБ", "coverage_gap_score"),
    ("10 Давление конкурентов", "competition_pressure"),
    ("11 Прокси стоимости", "cost_proxy"),
]


def cmap_for(col):
    vals = [float(f["properties"].get(col) or 0) for f in polys]
    lo, hi = min(vals), max(vals)
    if hi <= lo:
        hi = lo + 1e-9
    return cm.LinearColormap(
        colors=["#ffffcc", "#fed976", "#feb24c", "#fd8d3c", "#e31a1c", "#800026"], vmin=lo, vmax=hi
    )


def make_style(col):
    cmap = cmap_for(col)

    def _s(feature):
        v = float(feature["properties"].get(col) or 0)
        return {"fillColor": cmap(v), "color": "#333", "weight": 1, "fillOpacity": 0.55}

    return _s


for title, col in score_layers:
    fg = folium.FeatureGroup(name=title, show=title.startswith("01"))
    folium.GeoJson(
        {"type": "FeatureCollection", "features": polys},
        style_function=make_style(col),
        tooltip=folium.GeoJsonTooltip(fields=[f for f in tip_fields if f in polys[0]["properties"]], sticky=True),
    ).add_to(fg)
    fg.add_to(m)


def add_point_layer(name, df_or_gdf, color, cluster=True):
    if df_or_gdf is None or len(df_or_gdf) == 0:
        return
    if isinstance(df_or_gdf, pd.DataFrame):
        d = df_or_gdf.dropna(subset=["lat", "lon"], errors="ignore")
        if len(d) == 0:
            return
        gdf_pts = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d["lon"], d["lat"]), crs="EPSG:4326")
    else:
        gdf_pts = df_or_gdf
    fg = folium.FeatureGroup(name=name, show=False)
    grp = MarkerCluster().add_to(fg) if cluster and MarkerCluster else fg
    for _, r in gdf_pts.iterrows():
        folium.CircleMarker(
            location=[float(r["lat"]), float(r["lon"])],
            radius=4,
            color=color,
            weight=1,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
        ).add_to(grp)
    fg.add_to(m)


fg_top = folium.FeatureGroup(name="12 TOP-50 кандидатов", show=True)
for _, r in top50.iterrows():
    expl = html_module.escape(str(r.get("explanation", "")))
    html_p = f"<b>rank</b> {int(r['rank'])}<br/><b>h3</b> {r['h3_index']}<br/><b>final_score</b> {r['final_score']:.4f}<br/><b>explanation</b><br/>{expl}<br/><b>lat lon</b> {r['center_lat']}, {r['center_lon']}"
    folium.CircleMarker(
        location=[float(r["center_lat"]), float(r["center_lon"])],
        radius=8,
        color="red",
        fill=True,
        popup=folium.Popup(html_p, max_width=360),
    ).add_to(fg_top)
fg_top.add_to(m)

add_point_layer("13 Банкоматы ВТБ", vtb_atm_p, "green")
add_point_layer("14 Банкоматы конкурентов", comp_atm_p, "gray")
add_point_layer("15 Отделения ВТБ", vtb_branch_p, "darkgreen", cluster=False)
add_point_layer("16 Отделения конкурентов", comp_branch_p, "#555", cluster=False)
add_point_layer("17 Метро / станции", pts_transit, "purple")
add_point_layer("18 Торговые центры", pts_mall, "orange")
add_point_layer("19 Рынки", pts_market, "brown")
add_point_layer("20 Ярмарки (если загружены)", extract_lat_lon_from_any_df(loaded["weekend_fairs"][0]), "pink")
add_point_layer("21 Нестационарная торговля", extract_lat_lon_from_any_df(loaded["non_stationary_trade"][0]), "cadetblue")
add_point_layer("22 Офисы", pts_office, "#34495e")
add_point_layer("23 Вузы", pts_univ, "teal")
add_point_layer("24 Магазины", pts_shops, "blue")

if MiniMap:
    try:
        MiniMap(tile_layer="CartoDB positron", zoom_level_offset=-4).add_to(m)
    except Exception:
        pass
if Fullscreen:
    try:
        Fullscreen().add_to(m)
    except Exception:
        pass
if MeasureControl:
    try:
        MeasureControl(primary_length_unit="meters").add_to(m)
    except Exception:
        pass
folium.LayerControl(collapsed=False).add_to(m)
south, north = h3_features_enriched["center_lat"].min(), h3_features_enriched["center_lat"].max()
west, east = h3_features_enriched["center_lon"].min(), h3_features_enriched["center_lon"].max()
m.fit_bounds([[south - 0.03, west - 0.03], [north + 0.03, east + 0.03]])
map_path = OUT_DIR / "factor_layers_map.html"
m.save(str(map_path))
print("Карта сохранена", map_path)
''',
    )
)

NOTEBOOK_CELL_PIECES.append(("md", "# 22. Сохранение результатов"))
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''external_features_by_h3.to_parquet(OUT_DIR / "external_features_by_h3.parquet", index=False)
external_features_by_h3.to_csv(OUT_DIR / "external_features_by_h3.csv", index=False)
h3_features_enriched.drop(columns=["geometry"], errors="ignore").to_parquet(OUT_DIR / "h3_features_enriched.parquet", index=False)
h3_features_enriched.drop(columns=["geometry"], errors="ignore").to_csv(OUT_DIR / "h3_features_enriched.csv", index=False)
top50.to_csv(OUT_DIR / "top_atm_candidates_enriched.csv", index=False)

report = f"""# Краткий отчёт по внешним данным

1. Использованы транзакции data/target и OSM-слои в bbox Москвы по ячейкам H3.
2. OSM: osmnx {'доступен' if ox else 'недоступен / ошибки загрузки'}.
3. Локальные файлы data.mos: перечислены ключи loaded — см. вывод ячеек выше.
4. Банкоматы ВТБ (точки): {len(vtb_atm_p)}
5. Банкоматы конкурентов: {len(comp_atm_p)}
6. POI: metro={len(pts_transit)}, mall={len(pts_mall)}, рынки OSM={len(pts_market)}, офисы={len(pts_office)}, вузы={len(pts_univ)}.
7. Расстояния: great-circle / haversine через BallTree, радиус Земли {EARTH_RADIUS_M} м.
8. Скоринг: demand, traffic, population, cash_context, coverage_gap − competition − cost (веса как в notebook).
9. Top-10 H3: {", ".join(top50["h3_index"].astype(str).head(10).tolist())}
10. Ограничения: OSM неполон; data.mos вручную; cost_proxy ≠ аренда; пассажиропоток/население упрощены; haversine не улица.
11. Улучшения: изохроны, аренда, инкассация, граф дорог, свежие конкуренты.
"""
(OUT_DIR / "short_external_report.md").write_text(report, encoding="utf-8")
''',
    )
)

NOTEBOOK_CELL_PIECES.append(("md", "# 23. Финальный вывод"))
NOTEBOOK_CELL_PIECES.append(
    (
        "code",
        r'''print("Готово.")
print("Обогащенная таблица:", "outputs/h3_features_enriched.csv")
print("Top-кандидаты:", "outputs/top_atm_candidates_enriched.csv")
print("Многослойная карта:", "outputs/factor_layers_map.html")
print("Краткий отчет:", "outputs/short_external_report.md")
display(top50.head(10))
''',
    )
)

# --- Разбиение на Part1 / Part2 (отдельные notebook) ---
SPLIT_IDX = 12

NOTEBOOK_PART1 = NOTEBOOK_CELL_PIECES[:SPLIT_IDX] + [
    (
        "md",
        "## Чекпоинт Part 1\n\nСохраняем таблицу по H3 **до** OSM. Дальше — только в **`02b_osm_scoring_from_checkpoint.ipynb`**, чтобы не перечитывать гигантский `data.parquet`.\n\nФайл: `outputs/chk02_h3_features.parquet`",
    ),
    (
        "code",
        r'''OUT_DIR = BASE / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
_p = OUT_DIR / "chk02_h3_features.parquet"
h3_features.to_parquet(_p, index=False)
print("Чекпоинт:", _p.resolve())
''',
    ),
]

_PART2_INTRO = [
    (
        "md",
        """# 02b — OSM, расстояния, скоринг, карта

Запускайте **после** `02a_data_h3_checkpoint.ipynb`. Нужен файл `outputs/chk02_h3_features.parquet`.

OSM кэшируется в `outputs/chk02_osm_gdfs.pkl` — удалите его, чтобы скачать заново.""",
    ),
    (
        "code",
        r'''from pathlib import Path
import json
import os
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import BallTree
import branca.colormap as cm
import folium
import h3

try:
    import osmnx as ox
except Exception:
    ox = None
try:
    from folium.plugins import Fullscreen, MeasureControl, MiniMap, MarkerCluster
except Exception:
    MiniMap = Fullscreen = MeasureControl = MarkerCluster = None
from IPython.display import display

for pkg in "pyarrow geopandas shapely h3 folium branca osmnx scikit-learn requests".split():
    mod = "sklearn" if pkg == "scikit-learn" else pkg
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def get_resolution(cell):
    return h3.get_resolution(cell) if hasattr(h3, "get_resolution") else h3.h3_get_resolution(cell)


def cell_to_latlng(cell):
    return h3.cell_to_latlng(cell) if hasattr(h3, "cell_to_latlng") else h3.h3_to_geo(cell)


def cell_to_boundary(cell):
    return h3.cell_to_boundary(cell) if hasattr(h3, "cell_to_boundary") else h3.h3_to_geo_boundary(cell)


def latlng_to_cell(lat, lon, resolution):
    return h3.latlng_to_cell(lat, lon, resolution) if hasattr(h3, "latlng_to_cell") else h3.geo_to_h3(lat, lon, resolution)


def _find_project_root() -> Path:
    d = Path.cwd().resolve()
    for p in [d, *d.parents]:
        if (p / "scripts" / "_nb02_pipeline.py").exists():
            return p
        if (p / "02a_data_h3_checkpoint.ipynb").exists():
            return p
    return d


BASE = _find_project_root()
if Path.cwd().resolve() != BASE:
    os.chdir(BASE)
    print("Текущая папка была не корнем проекта — перешли в:", BASE.resolve())

OUT_DIR = BASE / "outputs"
RAW_DIR = BASE / "external_data" / "raw"
for d in (RAW_DIR, OUT_DIR, BASE / "external_data" / "processed"):
    d.mkdir(parents=True, exist_ok=True)

_chk = OUT_DIR / "chk02_h3_features.parquet"
if not _chk.exists():
    _found = sorted(BASE.rglob("chk02_h3_features.parquet"), key=lambda p: len(str(p)))
    if _found:
        _chk = _found[0]
        print("Найден чекпоинт вне outputs/:", _chk.resolve())
if not _chk.exists():
    raise FileNotFoundError(
        "Нет файла chk02_h3_features.parquet.\n"
        "— Запустите до конца **02a_data_h3_checkpoint.ipynb** (в конце сохраняется outputs/chk02_h3_features.parquet).\n"
        "— Или один раз полный **02_external_geo_features_and_layers_map.ipynb**.\n"
        "— Перезагрузите этот notebook с диска (File → Revert / закройте вкладку и откройте снова), если видите старый текст ошибки «Сначала 02a».\n"
        f"Искали: {(OUT_DIR / 'chk02_h3_features.parquet').resolve()}"
    )
h3_features = gpd.read_parquet(_chk)
RES = get_resolution(str(h3_features["h3_index"].iloc[0]))
print("Ячеек:", len(h3_features), "RES=", RES)
''',
    ),
]

NOTEBOOK_PART2 = _PART2_INTRO + NOTEBOOK_CELL_PIECES[SPLIT_IDX:]
