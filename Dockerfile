# Match pyproject.toml requires-python ">=3.12"
FROM python:3.12-slim

WORKDIR /app

# Install dependencies from pyproject.toml (no requirements.txt in repo)
COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

# Application code
COPY . /app/

# Config is read via os.getenv() in configs.py. Set env at runtime:
#   ECS: use task definition "environment" / "secrets"; no .env file needed.
#   Local: docker run -e VAR=val ... or compose env_file: .env (do not commit secrets)
EXPOSE 8000

CMD ["gunicorn", "-k", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000", "main:app"]
