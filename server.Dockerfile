# Dockerfile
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

# Copy the requirements.txt file into the container at /app
COPY ./server/requirements.txt /app/

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project into the working directory
COPY ./server /app/server
COPY ./client /app/client
COPY ./shared /app/shared
COPY scripts/ps/run_ps.sh /app/run_ps.sh
COPY compile_grpc.sh /app

RUN chmod +x /app/compile_grpc.sh

RUN ./compile_grpc.sh

RUN chmod +x /app/run_ps.sh

# Expose the port for the gRPC server
EXPOSE 4242

CMD ["./run_ps.sh", "1", "1"]
