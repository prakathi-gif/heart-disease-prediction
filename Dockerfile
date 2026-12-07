FROM python:3.12-slim

# Create non-root user and writable /app directory
RUN useradd -m -u 1000 user && mkdir -p /app && chown -R user:user /app

WORKDIR /app

COPY --chown=user:user requirements-flask.txt .
RUN pip install --no-cache-dir -r requirements-flask.txt

COPY --chown=user:user . .
RUN chown -R user:user /app

USER user

# Verify app imports and model loads cleanly as non-root user during build
RUN python -c "import flask_app; print('Startup check OK, threshold:', flask_app.THRESHOLD)" && rm -f /app/history.db

ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "gunicorn flask_app:app --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --access-logfile - --error-logfile -"]
