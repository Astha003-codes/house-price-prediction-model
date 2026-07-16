# Use official lightweight Python image
FROM python:3.12-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=5000

# Set working directory
WORKDIR /app

# Install system dependencies (needed for compiling certain packages if any)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first to utilize Docker layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Generate the raw data and train the model pipelines during container build
# This ensures that the .joblib model files are baked directly into the image
RUN python src/generate_data.py
RUN python src/train_model.py

# Expose port 5000 for the Flask server
EXPOSE 5000

# Start the Flask app using Flask dev server (or gunicorn for production)
CMD ["python", "app.py"]
