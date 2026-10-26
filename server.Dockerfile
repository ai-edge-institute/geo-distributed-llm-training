# Parameter server image (CPU). The image keeps the repository layout under /app (server/, client/, shared/,
# scripts/ps/), so that scripts/ps/run_ps.sh finds the repository root. The entry point,
# scripts/ps/run_ps_env.sh, reads the settings docker-compose.yml passes as environment variables (RPC_NUM_WORKERS,
# SYNC_SECONDS, RPC_MASTER_PORT, LOG_FOLDER, USE_LOW_PRECISION, GDLT_*); arguments after the image name are
# passed on to the parameter server.
FROM python:3.10-slim

# Set timezone
ENV TZ=America/New_York
RUN apt-get update && apt-get install -y \
    tzdata \
    openssh-server \
    htop \
    nano \
    vim \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

# Set environment variables to avoid Python buffering
ENV PYTHONUNBUFFERED=1

# Create and set the working directory inside the container
WORKDIR /app

# The pinned requirements of the repository (requirements.txt), with the CPU build of torch 2.5.1 installed first
# (the parameter server needs no GPU)
COPY ./requirements.txt /app/

# Install Python dependencies
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy the project into the working directory, keeping the repository layout
COPY ./server /app/server
COPY ./client /app/client
COPY ./shared /app/shared
COPY ./scripts/ps /app/scripts/ps
COPY compile_grpc.sh /app

RUN chmod +x /app/compile_grpc.sh /app/scripts/ps/run_ps.sh /app/scripts/ps/run_ps_env.sh

RUN ./compile_grpc.sh

# Expose the port for the gRPC server
EXPOSE 4242

CMD ["scripts/ps/run_ps_env.sh"]
