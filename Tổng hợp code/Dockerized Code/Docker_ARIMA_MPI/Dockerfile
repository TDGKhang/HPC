FROM ubuntu:22.04

# 1. Cài đặt các trình biên dịch (gcc, g++), MPI, OpenMP và SSH
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    g++ \
    libomp-dev \
    openmpi-bin \
    libopenmpi-dev \
    openssh-server \
    && rm -rf /var/lib/apt/lists/*

# 2. Cấu hình SSH để các node giao tiếp không cần mật khẩu (Bắt buộc cho MPI)
RUN mkdir /var/run/sshd && \
    echo 'root:root' | chpasswd && \
    sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/' /etc/ssh/sshd_config && \
    ssh-keygen -A && \
    ssh-keygen -t rsa -f /root/.ssh/id_rsa -q -N "" && \
    cat /root/.ssh/id_rsa.pub >> /root/.ssh/authorized_keys && \
    echo "StrictHostKeyChecking no" >> /etc/ssh/ssh_config

# 3. Tạo thư mục làm việc
WORKDIR /app

# 4. Copy toàn bộ file từ Windows vào Linux
COPY . /app/

# --- ÁP DỤNG ĐÚNG CÔNG THỨC CỦA BẠN ---
# Bước 4.1: Dùng chuẩn C (gcc) để biên dịch các file thư viện .c (như ctsa.c) thành .o
RUN gcc -c *.c -O3

# Bước 4.2: Dùng mpic++ (thay cho g++) biên dịch file C++ của bạn và link với file .o
# Chạy với chuẩn C++17 và xuất file vào /bin/ cho an toàn
RUN mpic++ -std=c++17 -fopenmp openmphpc2.cpp *.o -o /bin/arima_mpi -O3

# 5. Mở port cho SSH và chạy nền
EXPOSE 22
CMD ["/usr/sbin/sshd", "-D"]