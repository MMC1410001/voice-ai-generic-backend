# Use Python 3.11 slim image for smaller size
FROM python:3.11-slim

# Set working directory in container
WORKDIR /app

# Copy requirements first for better Docker layer caching
# This layer will be cached unless requirements.txt changes
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY main.py .
COPY firebase.py .

# Copy Firebase service account key
# Note: For production, consider using environment variables or volume mounts for security
COPY serviceAccountKey_python.json ./

# Expose port 8031 for FastAPI
EXPOSE 8031

# Command to run the application
# Use uvicorn directly for production (no reload)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8031"]

