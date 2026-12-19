# The demo app on the built-in fake robot, CPU only:
#   docker build -t archscope . && docker run --rm -p 8798:8798 archscope
FROM python:3.12-slim
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY archscope ./archscope
RUN pip install --no-cache-dir .
RUN useradd --create-home archscope
USER archscope
WORKDIR /home/archscope
EXPOSE 8798
CMD ["archscope", "demo", "--host", "0.0.0.0", "--port", "8798"]
