from __future__ import annotations

import base64
import json
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

STOCK_DB_HOST = "213.85.27.67"
STOCK_DB_PORT = 8822
STOCK_DB_BASE_PATH = "/stal_erp_work/hs/sklad/metal"
STOCK_DB_FORMS = ("Рулон", "Лента")
STOCK_DB_FINISHES = ("хк", "оц")
STOCK_DB_THICKNESSES = (
    "0.40",
    "0.45",
    "0.50",
    "0.55",
    "0.60",
    "0.65",
    "0.70",
    "0.80",
    "0.90",
    "1.00",
    "1.20",
    "1.50",
    "2.00",
    "2.50",
    "3.00",
    "4.00",
)
THICKNESS_FROM_CHARACTERISTIC_RE = re.compile(
    r"^\s*(\d+(?:[.,]\d+)?)\s*[xхXХ*]"
)


class StockDatabaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class StockItem:
    nomenclature: str
    characteristic: str
    series: str
    mass_tons: float
    width: float
    thickness: str
    steel_grade: str = ""
    flatness: str = ""
    thickness_tolerance: str = ""
    width_tolerance: str = ""
    surface_finish: str = ""
    oiling_type: str = ""
    weldability: str = ""
    standard: str = ""
    manufacturer: str = ""


def fetch_stock_items(
    *,
    product_form: str,
    finish: str,
    thickness: str,
    username: str,
    password: str,
    timeout_seconds: float = 20.0,
) -> list[StockItem]:
    product_name = build_product_name(product_form, finish)
    thickness = normalize_thickness(thickness)

    _wake_stock_database(timeout_seconds=min(timeout_seconds, 10.0))
    payload = _request_stock_payload(
        product_name=product_name,
        thickness=thickness,
        username=username,
        password=password,
        timeout_seconds=timeout_seconds,
    )
    return _parse_stock_payload(payload)


def build_product_name(product_form: str, finish: str) -> str:
    product_form = product_form.strip()
    finish = finish.strip().lower()
    if product_form not in STOCK_DB_FORMS:
        raise StockDatabaseError(
            f"Unsupported stock type: {product_form}. Expected one of: "
            f"{', '.join(STOCK_DB_FORMS)}."
        )
    if finish not in STOCK_DB_FINISHES:
        raise StockDatabaseError(
            f"Unsupported stock finish: {finish}. Expected one of: "
            f"{', '.join(STOCK_DB_FINISHES)}."
        )
    return f"{product_form} {finish}"


def normalize_thickness(value: str) -> str:
    thickness = value.strip().replace(",", ".")
    try:
        number = float(thickness)
    except ValueError as exc:
        raise StockDatabaseError("Thickness must be a number, for example 1.50.") from exc
    if number <= 0:
        raise StockDatabaseError("Thickness must be greater than zero.")
    return f"{number:.2f}"


def stock_items_to_available_rows(
    items: list[StockItem],
    mass_rounding_tons: float | None = None,
) -> list[dict[str, object]]:
    if mass_rounding_tons is None:
        return [
            {
                "width": item.width,
                "mass_tons": item.mass_tons,
                "quantity": 1,
                "series": item.series,
            }
            for item in items
            if item.width > 0 and item.mass_tons > 0
        ]

    if mass_rounding_tons <= 0:
        raise ValueError("Mass rounding increment must be greater than zero.")

    quantities: dict[tuple[float, float], int] = defaultdict(int)
    series_by_roll: dict[tuple[float, float], set[str]] = defaultdict(set)
    for item in items:
        if item.width <= 0 or item.mass_tons <= 0:
            continue

        rounded_mass = _round_stock_mass(item.mass_tons, mass_rounding_tons)
        key = (item.width, rounded_mass)
        quantities[key] += 1
        if item.series:
            series_by_roll[key].add(item.series)

    return [
        {
            "width": width,
            "mass_tons": mass_tons,
            "quantity": quantity,
            "series": ", ".join(sorted(series_by_roll.get((width, mass_tons), set()))),
        }
        for (width, mass_tons), quantity in sorted(quantities.items(), reverse=True)
    ]


def _round_stock_mass(mass_tons: float, increment: float) -> float:
    mass = Decimal(str(mass_tons))
    step = Decimal(str(increment))
    rounded = (mass / step).to_integral_value(rounding=ROUND_HALF_UP) * step
    return max(float(step), float(rounded.quantize(Decimal("0.001"))))


def _wake_stock_database(timeout_seconds: float) -> None:
    command = ["ping", "-c", "1", "-s", "321", STOCK_DB_HOST]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise StockDatabaseError(
            "Could not send the required wake-up ping to the stock database."
        ) from exc

    if result.returncode != 0:
        details = (result.stderr or result.stdout or "").strip()
        raise StockDatabaseError(
            "Stock database wake-up ping failed."
            + (f" Details: {details}" if details else "")
        )


def _request_stock_payload(
    *,
    product_name: str,
    thickness: str,
    username: str,
    password: str,
    timeout_seconds: float,
) -> Any:
    url = _stock_url(product_name=product_name, thickness=thickness)
    auth_header = _basic_auth_header(username=username, password=password)
    request = Request(url, headers={"Authorization": auth_header})

    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            body = response.read()
    except Exception as exc:
        raise StockDatabaseError("Stock database request failed.") from exc

    try:
        return json.loads(body.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StockDatabaseError("Stock database returned invalid JSON.") from exc


def _stock_url(*, product_name: str, thickness: str) -> str:
    product_segment = quote(product_name, safe="")
    thickness_segment = quote(thickness, safe="")
    return (
        f"http://{STOCK_DB_HOST}:{STOCK_DB_PORT}"
        f"{STOCK_DB_BASE_PATH}/{product_segment}/{thickness_segment}"
    )


def _basic_auth_header(*, username: str, password: str) -> str:
    token = f"{username}:{password}".encode("utf-8")
    return "Basic " + base64.b64encode(token).decode("ascii")


def _parse_stock_payload(payload: Any) -> list[StockItem]:
    if not isinstance(payload, list):
        raise StockDatabaseError("Stock database response must be a list.")

    items = []
    for index, row in enumerate(payload, start=1):
        if not isinstance(row, dict):
            raise StockDatabaseError(f"Stock row {index} is not an object.")
        characteristic = str(row.get("Характеристика") or "")
        thickness = str(row.get("Толщина") or "").strip()
        items.append(
            StockItem(
                nomenclature=str(row.get("Номенклатура") or ""),
                characteristic=characteristic,
                series=str(row.get("Серия") or ""),
                mass_tons=_required_float(row.get("Остаток"), f"row {index} Остаток"),
                width=_required_float(row.get("Ширина"), f"row {index} Ширина"),
                thickness=thickness or _thickness_from_characteristic(characteristic),
                steel_grade=str(row.get("МаркаСтали") or ""),
                flatness=str(row.get("Плоскостность") or ""),
                thickness_tolerance=str(row.get("ТочностьПрокатаПоТолщине") or ""),
                width_tolerance=str(row.get("ТочностьПрокатаПоШирине") or ""),
                surface_finish=str(row.get("ОтделкаПоверхности") or ""),
                oiling_type=str(row.get("ТипПромасливания") or ""),
                weldability=str(row.get("Свариваемость") or ""),
                standard=str(row.get("ТУГОСТ") or ""),
                manufacturer=str(row.get("Производитель") or ""),
            )
        )

    return items


def _thickness_from_characteristic(characteristic: str) -> str:
    match = THICKNESS_FROM_CHARACTERISTIC_RE.match(characteristic)
    if match is None:
        return ""

    try:
        return normalize_thickness(match.group(1))
    except StockDatabaseError:
        return match.group(1).replace(",", ".")


def _required_float(value: Any, label: str) -> float:
    if value is None or value == "":
        raise StockDatabaseError(f"Stock database response is missing {label}.")
    try:
        return float(str(value).strip().replace(",", "."))
    except ValueError as exc:
        raise StockDatabaseError(f"Stock database response has invalid {label}.") from exc
