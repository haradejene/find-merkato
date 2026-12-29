"""FastAPI application for Find Merkato's future ML prediction service."""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from find_merkato_ai import __version__
from find_merkato_ai.services.intent_prediction import (
    IntentPredictionService,
    ModelNotTrainedError,
)
from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)


class IntentRequest(BaseModel):
    """Request payload for bilingual intent prediction."""

    text: str = Field(..., min_length=1, description="User query in Amharic or English.")
    language: Optional[str] = Field(
        default=None,
        description="Optional ISO language code ('am' or 'en').",
    )


class IntentResponse(BaseModel):
    """Response payload returned by the intent prediction endpoint."""

    text: str
    language: Optional[str]
    intent: str
    confidence: float


def create_app(
    intent_service: Optional[IntentPredictionService] = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Find Merkato AI Service",
        version=__version__,
        description="Bilingual (Amharic and English) voice & intent ML service for Find Merkato.",
    )
    service = intent_service or IntentPredictionService.from_config()

    @application.get("/health")
    def health_check() -> dict[str, str]:
        """Return service health metadata."""
        return {"status": "ok", "version": __version__}

    @application.post("/predict-intent", response_model=IntentResponse)
    def predict_intent(payload: IntentRequest) -> IntentResponse:
        """Predict intent and probability confidence from user text."""
        try:
            result = service.predict(payload.text, language=payload.language)
            return IntentResponse(**result)
        except ModelNotTrainedError as exc:
            logger.warning("Intent prediction unavailable: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/transcribe")
    def transcribe_placeholder() -> dict[str, str]:
        """Placeholder endpoint for future ASR speech transcription."""
        raise HTTPException(
            status_code=501,
            detail=(
                "ASR transcription endpoint is not wired yet. "
                "Use SpeechToTextService during experimentation."
            ),
        )

    @application.post("/synthesize")
    def synthesize_placeholder() -> dict[str, str]:
        """Placeholder endpoint for future TTS audio synthesis."""
        raise HTTPException(
            status_code=501,
            detail="Text-to-speech endpoint is not implemented yet.",
        )

    return application


app = create_app()
