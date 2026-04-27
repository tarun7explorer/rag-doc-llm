"""
extraction/schema.py
====================
Pydantic model for structured shipment data extracted from logistics documents.
"""

from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, field_validator


class ShipmentData(BaseModel):
    shipment_id:       Optional[str]   = None
    shipper:           Optional[str]   = None
    consignee:         Optional[str]   = None
    pickup_datetime:   Optional[str]   = None
    delivery_datetime: Optional[str]   = None
    equipment_type:    Optional[str]   = None
    mode:              Optional[str]   = None
    rate:              Optional[float] = None
    currency:          Optional[str]   = None
    weight:            Optional[float] = None
    carrier_name:      Optional[str]   = None

    # ── Coerce rate / weight: accept "1,850.00" or "$1850" → float ─────────
    @field_validator("rate", "weight", mode="before")
    @classmethod
    def parse_numeric(cls, v):
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, str):
            # Strip currency symbols, commas, spaces, units like "lbs" "kg"
            cleaned = (
                v.replace("$", "").replace(",", "").replace("USD", "")
                 .replace("lbs", "").replace("kg", "").replace("LBS", "")
                 .strip()
            )
            try:
                return float(cleaned)
            except ValueError:
                return None   # can't parse → treat as not found
        return None

    # ── Coerce string fields: reject placeholder strings ───────────────────
    @field_validator(
        "shipment_id", "shipper", "consignee", "pickup_datetime",
        "delivery_datetime", "equipment_type", "mode", "currency",
        "carrier_name", mode="before",
    )
    @classmethod
    def clean_string(cls, v):
        if v is None:
            return None
        s = str(v).strip()
        if s.lower() in {"null", "none", "n/a", "na", "unknown", "", "-"}:
            return None
        return s

    # ── Helper: which fields are populated ─────────────────────────────────
    def populated_fields(self) -> list[str]:
        return [k for k, v in self.model_dump().items() if v is not None]

    # ── Helper: completeness ratio 0.0–1.0 ─────────────────────────────────
    def extraction_completeness(self) -> float:
        total = len(self.model_fields)
        filled = len(self.populated_fields())
        return round(filled / total, 4) if total > 0 else 0.0