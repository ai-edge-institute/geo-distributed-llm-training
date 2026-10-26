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

# Ubuntu 22.04 brings Python 3.10, the version the code needs (client/main.py uses `X | None` annotations) and
# every validation run used; the CUDA 12.4 runtime matches the CUDA build of torch 2.5.1 installed below.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
ARG password=ChangeMe
ARG DEBIAN_FRONTEND=noninteractive

# Set timezone
ENV TZ=America/New_York
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone
RUN apt-get update && apt-get install -y openssh-server htop nano vim

# These are required to enable ssh connection to use it on colosseum
RUN ssh-keygen -A
RUN mkdir -p /run/sshd
RUN echo "root:${password}" | chpasswd
RUN sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/g' /etc/ssh/sshd_config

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

# Copy the requirements.txt file into the container at /app
# Ensure you have a requirements.txt file with your dependencies listed
COPY ./client/requirements.txt /app/

# Install dependencies from requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy the entire project into working dir
COPY ./client /app/client
COPY ./shared /app/shared
COPY compile_grpc.sh /app

RUN chmod +x /app/compile_grpc.sh

RUN ./compile_grpc.sh

CMD ["python", "-m", "client.main"]