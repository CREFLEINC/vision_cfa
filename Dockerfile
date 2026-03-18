FROM  pytorch/pytorch:2.4.1-cuda11.8-cudnn9-runtime
ENV CUDA_HOME=/usr/local/cuda
RUN mkdir /torch
WORKDIR /torch
COPY . .

RUN apt-get update
RUN apt-get -y install vim
RUN apt-get -y install git-core
RUN apt-get -y install libsm6 libxext6 libxrender-dev libglib2.0-0
RUN apt-get -y install libgl1-mesa-glx
RUN apt-get -y install gcc

RUN pip install --upgrade pip
RUN pip install opencv-python
RUN pip install git+https://github.com/cocodataset/panopticapi.git#egg=panopticapi
RUN pip install -U scikit-learn
RUN pip install scikit-image
RUN pip install matplotlib
RUN pip install torchvision
RUN pip install tqdm
RUN pip install numpy
RUN pip install kornia
RUN pip install Pillow
RUN pip install einops
RUN pip install numpy
RUN pip install mlflow
RUN pip install onnx
RUN pip install onnxruntime-gpu
RUN pip install optimum[onnxruntime-gpu]
RUN pip install albumentations
RUN pip install timm
RUN pip install pycocotools
RUN pip install yapf
RUN pip install addict
RUN pip install termcolor
RUN pip install Cython
RUN pip install submitit
