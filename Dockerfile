FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default runs Streamlit UI on port 8501; override CMD to run FastAPI on port 8000:
# uvicorn api.main:app --host 0.0.0.0 --port 8000
EXPOSE 8501 8000

CMD ["streamlit", "run", "ui/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
