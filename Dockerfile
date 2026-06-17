FROM python:3.10-slim

WORKDIR /app

# Cài đặt các thư viện hệ thống cần thiết cho librosa (như libsndfile1 để đọc file âm thanh)
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Copy file requirements và cài đặt python packages
COPY requirements.txt ./
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy toàn bộ mã nguồn dự án vào container (bao gồm cả thư mục Main và file weights)
COPY . .

# Hugging Face Spaces mặc định ánh xạ cổng 7860 cho container
EXPOSE 7860

ENTRYPOINT ["streamlit", "run", "streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0"]
