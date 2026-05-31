# 1. Dùng hệ điều hành Linux có cài sẵn trình biên dịch GCC
FROM gcc:latest

# 2. Tạo một thư mục làm việc bên trong Container
WORKDIR /app

# 3. Copy toàn bộ file từ Windows vào Linux
COPY . /app/

# 4. Dùng chuẩn C (gcc) để biên dịch các file thư viện .c
RUN gcc -c *.c -O3

# 5. FIX LỖI: Xuất file chạy ra hẳn thư mục /bin của Linux để cất giữ an toàn
RUN g++ -fopenmp openmphpc2.cpp *.o -o /bin/arima_app -O3

# 6. Gọi file chạy từ thư mục an toàn đó
CMD ["/bin/arima_app"]