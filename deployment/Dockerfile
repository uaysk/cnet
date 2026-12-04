FROM python:3.13.5-slim
WORKDIR /opt/cnet
COPY locks/cpu-py313-linux-x86_64.txt /opt/cnet/requirements.txt
RUN python -m pip install --no-cache-dir --require-hashes -r /opt/cnet/requirements.txt
COPY cnet /opt/cnet/cnet
COPY mamba3_p40 /opt/cnet/mamba3_p40
RUN python -m cnet smoke /opt/cnet/sample --epochs 1 && chmod -R a+rX /opt/cnet/sample
USER 65532:65532
EXPOSE 8080
CMD ["python", "-m", "cnet", "serve", "/opt/cnet/sample", "--bind", "0.0.0.0", "--port", "8080"]
