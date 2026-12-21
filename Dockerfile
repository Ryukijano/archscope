# ACT driving LeRobot's ALOHA simulator, with the whole app, on a CPU:
#   docker build -t archscope . && docker run --rm -p 8798:8798 archscope
# The checkpoint downloads on first start. For SmolVLA in LIBERO, run with a GPU: archscope demo libero.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libosmesa6 libgl1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY archscope ./archscope
RUN pip install --no-cache-dir ".[lerobot]"
RUN useradd --create-home archscope
USER archscope
WORKDIR /home/archscope
ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
EXPOSE 8798
CMD ["archscope", "demo", "aloha", "--host", "0.0.0.0", "--port", "8798"]
