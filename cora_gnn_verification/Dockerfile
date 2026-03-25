# get image
FROM tobiasladnertum/cora:r2023b

# copy files into container
WORKDIR /code
COPY cora ./cora
RUN sudo chown -R matlab ./cora

COPY scripts ./scripts
COPY experiments ./experiments

RUN sudo mkdir ./results
RUN sudo chown -R matlab ./results

# copy license file into docker
# COPY license.lic /home/matlab/Documents/MATLAB

# change to default user
USER matlab
WORKDIR /code