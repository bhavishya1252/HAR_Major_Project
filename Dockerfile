FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    DEBUG=False

WORKDIR /app

# OpenCV headless system dependency
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY models/ ./models/
COPY src/ ./src/
COPY har_website/ ./har_website/

RUN python har_website/manage.py collectstatic --noinput

EXPOSE 8000

CMD ["sh", "-c", "python har_website/manage.py migrate --noinput && gunicorn --chdir har_website har_website.wsgi:application --bind 0.0.0.0:${PORT} --workers 2 --threads 4 --timeout 120"]
