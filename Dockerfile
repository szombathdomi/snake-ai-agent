FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY models ./models
ENV PYTHONPATH=/app/src

EXPOSE 5000
CMD ["uvicorn", "snake_agent.api:app", "--host", "0.0.0.0", "--port", "5000", "--no-access-log"]
