FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    git-lfs \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    curl \
    wget \
    file \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3.10 /usr/bin/python
RUN pip3 install --upgrade pip

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /app/models /tmp/uploads

RUN pip install huggingface_hub && \
    python -c "from huggingface_hub import hf_hub_download; \
    hf_hub_download(repo_id='leeyunjai/yolo11-firedetect', \
                    filename='firedetect-11x.pt', \
                    local_dir='/app/models', \
                    local_dir_use_symlinks=False)"

# Verificar que el archivo del modelo de vision se descargó correctamente
RUN ls -lh /app/models/ && \
    file /app/models/firedetect-11x.pt

COPY app_vertex.py .

ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0
ENV AIP_HTTP_PORT=8080
ENV AIP_HEALTH_ROUTE=/health
ENV AIP_PREDICT_ROUTE=/predict

EXPOSE 8080

CMD ["python", "app_vertex.py"]