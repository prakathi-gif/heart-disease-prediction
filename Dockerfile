FROM python:3.12-slim

# Create non-root user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user

WORKDIR /app

COPY --chown=user:user requirements-flask.txt .
RUN pip install --no-cache-dir -r requirements-flask.txt

COPY --chown=user:user . .

USER user

ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "gunicorn flask_app:app --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4"]
