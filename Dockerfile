FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MPLBACKEND=Agg

WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p /app/output

VOLUME ["/app/config", "/app/output"]

ENTRYPOINT ["python", "-m", "heat_simulator.main"]
CMD ["config/simulation.json", "--output-dir", "output"]
