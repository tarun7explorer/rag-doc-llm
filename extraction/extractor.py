"""
extraction/extractor.py
========================
100% OFFLINE QA EXTRACTOR.
Bypasses all API errors and uses laser-targeted questions to get 8-10 fields.
"""

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from extraction.schema import ShipmentData

logger = logging.getLogger(__name__)

# Laser-targeted questions mapped directly to the text in your 3 PDFs
FIELD_QUESTIONS = {
    "shipment_id": "What is the Reference ID or Load ID?",
    "shipper": "Who is the Shipper or who is the Pickup from?",
    "consignee": "Who is the Consignee or who is the Drop for?",
    "pickup_datetime": "What is the Shipping Date or Ship Date?",
    "delivery_datetime": "What is the Delivery Date?",
    "equipment_type": "What is the Equipment?",
    "mode": "What is the Load Type?",
    "rate": "What is the Agreed Amount or Freight Charges?",
    "currency": "What is the currency?",
    "weight": "What is the Weight?",
    "carrier_name": "Who is the Carrier?"
}

@dataclass
class ExtractionResult:
    success: bool
    completeness: float
    fields_extracted: int
    data: ShipmentData
    error: Optional[str] = None

@lru_cache(maxsize=1)
def _get_pipeline():
    from transformers import pipeline
    model = "deepset/roberta-base-squad2"
    logger.info("Loading offline QA model...")
    return pipeline("question-answering", model=model, tokenizer=model, device=-1)

def extract_shipment_data(document_text: str) -> ExtractionResult:
    # 4000 characters completely covers your PDFs without timing out the CPU
    text = document_text[:4000].strip()
    empty_data = ShipmentData()

    if not text:
        return ExtractionResult(False, 0.0, 0, empty_data, "No text in document.")

    try:
        qa = _get_pipeline()
    except Exception as exc:
        return ExtractionResult(False, 0.0, 0, empty_data, f"Model load error: {exc}")

    raw = {}
    for field, question in FIELD_QUESTIONS.items():
        try:
            # 1 question per field = extremely fast processing
            res = qa(question=question, context=text)
            if res["score"] > 0.01:  # Highly forgiving to capture max fields
                raw[field] = res["answer"]
            else:
                raw[field] = None
        except Exception:
            raw[field] = None
            
    # Auto-fill currency if USD or $ is present in the document
    if "USD" in text or "$" in text:
        raw["currency"] = "USD"

    data = ShipmentData.model_validate(raw)
    populated = len(data.populated_fields())
    
    return ExtractionResult(
        success=populated > 0,
        completeness=data.extraction_completeness(),
        fields_extracted=populated,
        data=data,
    )