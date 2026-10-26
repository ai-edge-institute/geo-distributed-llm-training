#==================================================================================
#       Copyright (c) 2023 Northeastern University
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#          http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#==================================================================================
# The header above is the attribution of the Colosseum container definition this file started from; the licence
# text is in third_party/colosseum/LICENSE (third_party/README.md).

# Ubuntu 22.04 brings Python 3.10, the version the code needs (client/main.py uses `X | None` annotations) and
# every validation run used; the CUDA 12.4 runtime matches the CUDA build of torch 2.5.1 installed below.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
ARG DEBIAN_FRONTEND=noninteractive
# SSH server with root login for the Colosseum testbed (docs/colosseum.md): off by default. ENABLE_SSH=1 installs
# it and sets the root password ROOT_PASSWORD, which then has to be given (there is no default):
#   docker build -f client.Dockerfile --build-arg ENABLE_SSH=1 --build-arg ROOT_PASSWORD=<password> .
# Build arguments are recorded in the image history (docker history): change the password after the first login.
ARG ENABLE_SSH=0
ARG ROOT_PASSWORD

# Set timezone
ENV TZ=America/New_York
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone
RUN apt-get update && apt-get install -y htop nano vim

# Required to log in over ssh on Colosseum; only with ENABLE_SSH=1
RUN if [ "$ENABLE_SSH" = 1 ]; then \
        if [ -z "$ROOT_PASSWORD" ]; then echo "ENABLE_SSH=1 needs --build-arg ROOT_PASSWORD=<password>" >&2; exit 1; fi; \
        apt-get install -y openssh-server \
        && ssh-keygen -A \
        && mkdir -p /run/sshd \
        && echo "root:${ROOT_PASSWORD}" | chpasswd \
        && sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/g' /etc/ssh/sshd_config; \
    elif [ "$ENABLE_SSH" != 0 ]; then echo "ENABLE_SSH must be 0 or 1 (got '$ENABLE_SSH')" >&2; exit 1; fi

# Delete apt libraries to reduce the size of the final image
RUN rm -rf /var/lib/apt/lists/*

# Install sudo, git , tmux python3-is-python, gcc, g++, make, cmake, python3-distutils, python3-apt,  python3-pip
RUN apt-get update && apt-get install -y sudo git tmux python-is-python3 gcc g++ make cmake python3-distutils python3-apt python3-pip

# Install python packages
RUN pip3 install --upgrade pip

# install pytorch: 2.5.1, the CUDA 12.4 build from the PyTorch index (torchvision and torchaudio are not used)
RUN pip3 install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# Set environment variables to avoid Python buffering and ensure output is logged immediately
ENV PYTHONUNBUFFERED=1

# Create and set the working directory inside the container
WORKDIR /app

# The pinned requirements of the repository (requirements.txt; torch 2.5.1 is already installed above)
COPY ./requirements.txt /app/

# Install dependencies from requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy the entire project into working dir
COPY ./client /app/client
COPY ./shared /app/shared
COPY compile_grpc.sh /app

RUN chmod +x /app/compile_grpc.sh

RUN ./compile_grpc.sh

CMD ["python", "-m", "client.main"]