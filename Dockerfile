# Runs the monthly monitoring with the same packages as GitHub Actions
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY data/ data/
COPY model/ model/

RUN useradd --create-home appuser && mkdir reports && chown -R appuser /app
USER appuser

CMD ["python", "src/monitor.py"]
