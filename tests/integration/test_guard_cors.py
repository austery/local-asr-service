"""Exercise CORS preflight on the production ASGI app."""

import pytest
from httpx import ASGITransport, AsyncClient

from src.config import ALLOWED_ORIGINS
from src.main import app


@pytest.mark.asyncio
async def test_production_app_allows_configured_cors_preflight() -> None:
    origin = "https://client.example" if ALLOWED_ORIGINS == "*" else ALLOWED_ORIGINS.split(",")[0]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.options(
            "/v1/audio/transcriptions",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
