FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY . .
ENV HF_HOME=/app/.hf_cache
RUN python src/build_index.py

RUN useradd -m -u 1000 user && chown -R user /app
USER user

ENV API_URL=http://127.0.0.1:8000
EXPOSE 7860
CMD ["sh", "-c", "uvicorn api.main:app --host 127.0.0.1 --port 8000 & sleep 25 && streamlit run app/streamlit_app.py --server.port 7860 --server.address 0.0.0.0 --server.headless true"]