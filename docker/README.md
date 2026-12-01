# Docker Files for DynoSAM

Base images are pulled from [docker-ros-ml-images](https://github.com/ika-rwth-aachen/docker-ros-ml-images)

- `Dockerfile.amd64` is a linux/amd64 image tested on x86_64 desktop
- `Dockerfile.l4t_jetpack6` is build from linux/arm64 tested on an NVIDIA ORIN NX with Jetpack 6

## Jetson Settings
```
Architecture | aarch64
Ubuntu | 22.04.5 LTS (Jammy Jellyfish)
Jetson Linux | 36.4.7
Python | 3.10.12
ROS | jazzy
CMake | 3.22.1
CUDA | 12.6.77-1
cuDNN | 9.3.0.75-1
TensorRT | 10.7.0.23-1+cuda12.6
PyTorch | 2.8.0
GPUs | (Orin (nvgpu))
OpenCV | 4.10.0
```

> NOTE: The CUDA/Pytorch/TensorRT versions settings come with the base dockerfile but in practice we have been using CUDA 12.9. 

## Other versioning
```txt
matplotlib=3.6.3
numpy=1.26.4
```


## Developer Notes
- For jp7 build we cannot use cuda 13.1 (https://forums.developer.nvidia.com/t/cuda-13-2-1-runtime-image-cant-run-on-r39-2-sample-rootfs-for-orin-nano/372683) and therefore we build with cuda 13.3 and `NVIDIA_DISABLE_REQUIRE=true` to bypass an outdated driver-version requirement in the image.

When building via docker-compose, the general workflow is still to create a container in the background and then do development separately. The compose script will keep the containing running endlessly but it can be useful to launch it in the background
```
docker compose up -d
```