# ─────────────────────────────────────────────────────────────────────────────
# Autonomous AI Agent — Dockerfile
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

LABEL maintainer="Autonomous AI Agent"
LABEL description="Autonomous AI agent for employee data generation and spreadsheet import"

# System dependencies for odfpy and Google API client
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (cache layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Create directories for outputs and credentials
RUN mkdir -p output credentials

# Non-root user for security
RUN useradd -m -u 1000 agent && chown -R agent:agent /app
USER agent

# Environment variables (overridden via docker-compose.yml or -e flags)
ENV AGENT_MODEL=claude
ENV LOG_LEVEL=INFO
ENV EXCEL_BACKEND=openpyxl

# Default command: run the agent with a sample instruction
# Override with: docker run ... python main.py "<your instruction>"
ENTRYPOINT ["python", "main.py"]
CMD ["Create a sample employee CSV and import it into Excel and Google Sheets."]
