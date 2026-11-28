import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def client(anyio_backend: str):
    application = create_app(
        settings=Settings(_env_file=None, ai_enabled=False, service_api_key="synthetic-test-service-key")
    )
    async with application.router.lifespan_context(application):
        async with AsyncClient(
            transport=ASGITransport(app=application),
            base_url="http://testserver",
            headers={"X-Service-API-Key": "synthetic-test-service-key"},
        ) as test_client:
            yield test_client
