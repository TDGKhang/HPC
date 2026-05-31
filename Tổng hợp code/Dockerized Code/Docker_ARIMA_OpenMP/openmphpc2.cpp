#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <cmath>
#include <chrono>
#include <map>
#include <omp.h>
#include "ctsa.h" // Thư viện ARIMA thật

using namespace std;

// --- 1. CẤU TRÚC DỮ LIỆU ---
struct DataPoint {
    string date;
    double close;
    double log_return;
};

// --- 2. ĐỌC VÀ GOM NHÓM DỮ LIỆU TỪ CSV (ĐÃ THÊM BỘ LỌC NGÀY) ---
map<string, vector<DataPoint>> read_top50_csv(const string& filename) {
    map<string, vector<DataPoint>> data_map;
    ifstream file(filename);

    if (!file.is_open()) {
        cout << "LOI: Khong the mo file '" << filename << "'!" << endl;
        return data_map;
    }

    string line;
    getline(file, line); // Bỏ qua header

    int row_count = 0;
    int skipped_count = 0; // Đếm số dòng bị loại bỏ

    while (getline(file, line)) {
        stringstream s(line);
        string time, open, high, low, close_str, volume, symbol;

        getline(s, time, ',');
        getline(s, open, ',');
        getline(s, high, ',');
        getline(s, low, ',');
        getline(s, close_str, ',');
        getline(s, volume, ',');
        getline(s, symbol);

        // --- BỘ LỌC THỜI GIAN NẰM Ở ĐÂY ---
        // Bỏ qua nếu ngày nhỏ hơn 01/01/2015 hoặc lớn hơn 01/01/2025
        if (time < "2015-01-01" || time > "2025-01-01") {
            skipped_count++;
            continue; // Nhảy sang dòng tiếp theo, không nạp vào RAM
        }
        // -----------------------------------

        if (!symbol.empty() && symbol.back() == '\r') {
            symbol.pop_back();
        }

        DataPoint dp;
        dp.date = time;
        try {
            dp.close = stod(close_str);
        }
        catch (...) {
            continue;
        }

        data_map[symbol].push_back(dp);
        row_count++;
    }

    cout << "Da doc thanh cong " << row_count << " dong du lieu (Tu 2015 den 2025)." << endl;
    cout << "Da bo qua " << skipped_count << " dong nam ngoai khoang thoi gian nay." << endl;

    return data_map;
}

// --- 3. TÍNH LOG-RETURN ---
void calculate_log_returns(map<string, vector<DataPoint>>& data_map) {
    for (auto& pair : data_map) {
        auto& data = pair.second;
        double prev_close = -1.0;

        for (auto& dp : data) {
            if (prev_close != -1.0) {
                dp.log_return = log(dp.close / prev_close);
            }
            else {
                dp.log_return = 0.0;
            }
            prev_close = dp.close;
        }
    }
}

// --- 4. KHỚP MÔ HÌNH ARIMA THẬT ---
double predict_arima_real(const vector<double>& window_data, int p, int d, int q) {
    int N = window_data.size();
    double* data_ptr = const_cast<double*>(window_data.data());

    arima_object obj = arima_init(p, d, q, N);
    arima_exec(obj, data_ptr);

    int steps_to_forecast = 1;
    vector<double> forecast_result(steps_to_forecast);
    vector<double> standard_error(steps_to_forecast);

    arima_predict(obj, data_ptr, steps_to_forecast, forecast_result.data(), standard_error.data());
    double predicted_value = forecast_result[0];

    arima_free(obj);
    return predicted_value;
}

// --- 5. ROLLING FORECAST SONG SONG & GHI FILE TUẦN TỰ ---
void rolling_forecast_to_csv(const vector<DataPoint>& data, int window_size, int p, int d, int q, const string& symbol, ofstream& out_file) {
    int total_steps = data.size() - window_size;
    vector<double> predictions(total_steps, 0.0);

    // BƯỚC 5.1: TÍNH TOÁN SONG SONG 100% CÔNG SUẤT (Lưu kết quả tạm vào mảng predictions)
#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < total_steps; t++) {
        vector<double> window;
        window.reserve(window_size);
        for (int i = 0; i < window_size; i++) {
            window.push_back(data[t + i].log_return);
        }
        predictions[t] = predict_arima_real(window, p, d, q);
    }

    // BƯỚC 5.2: GHI VÀO FILE CSV TUẦN TỰ (Đảm bảo an toàn luồng và tốc độ ổ đĩa)
    for (int t = 0; t < total_steps; t++) {
        string current_date = data[t + window_size].date;
        double actual = data[t + window_size].log_return;

        // Ghi theo định dạng CSV tiêu chuẩn
        out_file << symbol << ","
            << current_date << ","
            << actual << ","
            << predictions[t] << "\n";
    }
}

int main() {
    auto start_time = chrono::high_resolution_clock::now();

    string input_csv = "Top50_history.csv";
    string output_csv = "arima_omp_results.csv"; // File kết quả đầu ra

    // Khởi tạo file kết quả và ghi dòng Header đầu tiên
    ofstream out_file(output_csv);
    if (!out_file.is_open()) {
        cout << "LOI: Khong the tao file dau ra " << output_csv << endl;
        return -1;
    }
    out_file << "symbol,date,actual,predicted\n";

    cout << "Dang doc file nguon: " << input_csv << "..." << endl;
    auto data_map = read_top50_csv(input_csv);
    calculate_log_returns(data_map);

    int window_size = 250;
    int min_rows = 1500;
    int processed_symbols = 0;

    // Khởi tạo tham số ARIMA(1,1,1)
    int p = 1, d = 1, q = 1;

    // Duyệt qua từng mã cổ phiếu để chạy dự báo cuốn chiếu
    for (const auto& pair : data_map) {
        string symbol = pair.first;
        const auto& data = pair.second;

        // --- ĐOẠN CODE MỚI THÊM: CHẶN CÁC MÃ GÂY LỖI NaN ---
        if (symbol == "GEX" || symbol == "VGC" || symbol == "VHM") {
            cout << "[SKIP] Bo qua ma " << symbol << " de tranh loi NaN (du lieu khong on dinh)." << endl;
            continue; // Bỏ qua toàn bộ phần dưới, nhảy sang mã tiếp theo
        }
        // ---------------------------------------------------

        if (data.size() < min_rows) {
            continue;
        }

        cout << "[RUN] Chay ARIMA & Xuat CSV cho ma: " << symbol << " (" << data.size() << " dong)..." << flush;

        auto t0 = chrono::high_resolution_clock::now();

        // Gọi hàm dự báo kết hợp ghi file CSV
        rolling_forecast_to_csv(data, window_size, p, d, q, symbol, out_file);

        auto t1 = chrono::high_resolution_clock::now();
        chrono::duration<double> t_diff = t1 - t0;

        cout << " Hoan thanh trong " << t_diff.count() << "s" << endl;
        processed_symbols++;
    }

    // Đóng file sau khi hoàn thành toàn bộ chương trình
    out_file.close();

    auto end_time = chrono::high_resolution_clock::now();
    chrono::duration<double> duration = end_time - start_time;

    cout << "\n=========================================" << endl;
    cout << "Da xu ly va xuat file thanh cong cho: " << processed_symbols << " ma co phieu." << endl;
    cout << "=> KET QUA DA LUU TAI: " << output_csv << endl;
    cout << ">>> TONG THOI GIAN CHAY PHAN GIAI = " << duration.count() << " giay <<<" << endl;
    cout << "=========================================" << endl;

    return 0;
}