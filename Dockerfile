FROM python:3.13-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY cardiosure ./cardiosure
COPY models/cardiosure.json ./models/cardiosure.json
COPY api.py .
RUN useradd app
USER app
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
