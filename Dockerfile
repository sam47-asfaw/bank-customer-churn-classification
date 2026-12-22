FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY churn ./churn
COPY docs ./docs

EXPOSE 8080

CMD ["waitress-serve", "--listen=0.0.0.0:8080", "churn.app:app"]
