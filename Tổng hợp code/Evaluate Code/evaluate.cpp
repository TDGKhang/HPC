#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <map>
#include <cmath>
#include <algorithm>
#include <iomanip>

using namespace std;

// Cấu trúc lưu trữ 1 dòng kết quả
struct Record {
    double actual;
    double predicted;
};

// Cấu trúc lưu trữ Metrics cho 1 mã cổ phiếu
struct Metrics {
    string symbol;
    int n;
    double rmse;
    double mae;
    double smape;
    double dir_acc;
    double theils_u;
};

// Hàm lấy dấu của một số (dùng cho Directional Accuracy)
int sign(double x) {
    if (x > 1e-9) return 1;
    if (x < -1e-9) return -1;
    return 0;
}

// HÀM TÍNH TOÁN METRICS Y HỆT PYTHON
Metrics compute_metrics(const string& symbol, const vector<Record>& records) {
    Metrics m;
    m.symbol = symbol;
    m.n = records.size();

    double sum_sq_err = 0.0;
    double sum_abs_err = 0.0;
    double sum_smape = 0.0;
    int smape_count = 0;
    int dir_acc_count = 0;
    double sum_sq_actual = 0.0;

    for (const auto& r : records) {
        double a = r.actual;
        double p = r.predicted;
        double err = a - p;

        // RMSE & MAE prep
        sum_sq_err += err * err;
        sum_abs_err += abs(err);

        // sMAPE prep
        double denom = (abs(a) + abs(p)) / 2.0;
        if (denom > 1e-10) {
            sum_smape += (abs(err) / denom);
            smape_count++;
        }

        // Directional Accuracy prep
        if (sign(a) == sign(p)) {
            dir_acc_count++;
        }

        // Theil's U prep
        sum_sq_actual += a * a;
    }

    // Tính toán số liệu cuối cùng
    m.rmse = sqrt(sum_sq_err / m.n);
    m.mae = sum_abs_err / m.n;
    m.smape = (smape_count > 0) ? (sum_smape / smape_count) * 100.0 : 0.0;
    m.dir_acc = ((double)dir_acc_count / m.n) * 100.0;

    double denom_u = sqrt(sum_sq_actual / m.n);
    m.theils_u = (denom_u > 0) ? (m.rmse / denom_u) : NAN;

    return m;
}

int main() {
    string filename = "arima_omp_results.csv";
    ifstream file(filename);

    if (!file.is_open()) {
        cout << "LOI: Khong tim thay file " << filename << ". Hay chay code OpenMP truoc!" << endl;
        return -1;
    }

    map<string, vector<Record>> all_results;
    string line;

    // Bỏ qua dòng header
    getline(file, line);

    // ĐỌC DỮ LIỆU TỪ CSV
    while (getline(file, line)) {
        stringstream s(line);
        string symbol, date, actual_str, predicted_str;

        getline(s, symbol, ',');
        getline(s, date, ',');
        getline(s, actual_str, ',');
        getline(s, predicted_str, ',');

        Record r;
        try {
            r.actual = stod(actual_str);
            r.predicted = stod(predicted_str);
            all_results[symbol].push_back(r);
        }
        catch (...) {
            continue; // Bỏ qua dòng lỗi
        }
    }

    // TÍNH TOÁN METRICS CHO TỪNG MÃ
    vector<Metrics> metrics_list;
    double total_rmse = 0, total_mae = 0, total_smape = 0, total_dir_acc = 0, total_theils = 0;
    int valid_theils = 0;

    for (const auto& pair : all_results) {
        Metrics m = compute_metrics(pair.first, pair.second);
        metrics_list.push_back(m);

        total_rmse += m.rmse;
        total_mae += m.mae;
        total_smape += m.smape;
        total_dir_acc += m.dir_acc;
        if (!isnan(m.theils_u)) {
            total_theils += m.theils_u;
            valid_theils++;
        }
    }

    int total_symbols = metrics_list.size();

    // IN BẢNG TỔNG HỢP CÁC METRIC
    cout << left << setw(10) << "Symbol" << setw(8) << "N"
        << setw(12) << "RMSE" << setw(12) << "MAE"
        << setw(12) << "sMAPE(%)" << setw(15) << "Dir.Acc(%)" << "Theil's U\n";
    cout << string(80, '-') << "\n";

    for (const auto& m : metrics_list) {
        cout << left << setw(10) << m.symbol << setw(8) << m.n
            << fixed << setprecision(6) << setw(12) << m.rmse
            << setw(12) << m.mae
            << setprecision(3) << setw(12) << m.smape
            << setprecision(2) << setw(15) << m.dir_acc
            << setprecision(4) << m.theils_u << "\n";
    }

    cout << "\nGhi chu:\n";
    cout << "  RMSE        : sai so tuyet doi log-return (nho hon = tot hon)\n";
    cout << "  MAE         : sai so tuyet doi trung binh\n";
    cout << "  sMAPE (%)   : symmetric MAPE, an toan khi actual ~ 0\n";
    cout << "  Dir. Acc(%) : % du bao dung chieu tang/giam (> 50% la tot hon random)\n";
    cout << "  Theil's U   : < 1 tot hon naive forecast, = 0 hoan hao\n\n";

    // LỌC TOP 5 RMSE THẤP NHẤT
    sort(metrics_list.begin(), metrics_list.end(), [](const Metrics& a, const Metrics& b) {
        return a.rmse < b.rmse;
        });

    cout << "=== Top 5 ma co RMSE thap nhat (du bao tot nhat) ===\n";
    cout << left << setw(10) << "Symbol" << setw(12) << "RMSE" << setw(12) << "MAE" << "Dir.Acc(%)\n";
    for (int i = 0; i < min(5, total_symbols); i++) {
        cout << left << setw(10) << metrics_list[i].symbol
            << fixed << setprecision(6) << setw(12) << metrics_list[i].rmse
            << setw(12) << metrics_list[i].mae
            << setprecision(2) << metrics_list[i].dir_acc << "\n";
    }

    // LỌC TOP 5 DIRECTIONAL ACCURACY CAO NHẤT
    sort(metrics_list.begin(), metrics_list.end(), [](const Metrics& a, const Metrics& b) {
        return a.dir_acc > b.dir_acc; // Sắp xếp giảm dần
        });

    cout << "\n=== Top 5 ma co Directional Accuracy cao nhat ===\n";
    cout << left << setw(10) << "Symbol" << setw(15) << "Dir.Acc(%)" << setw(12) << "RMSE" << "Theil's U\n";
    for (int i = 0; i < min(5, total_symbols); i++) {
        cout << left << setw(10) << metrics_list[i].symbol
            << fixed << setprecision(2) << setw(15) << metrics_list[i].dir_acc
            << setprecision(6) << setw(12) << metrics_list[i].rmse
            << setprecision(4) << metrics_list[i].theils_u << "\n";
    }

    // IN TỔNG HỢP TOÀN THỊ TRƯỜNG
    cout << "\n=== Tong hop Toan thi truong ===\n";
    cout << fixed << setprecision(6);
    cout << "  RMSE trung binh      : " << (total_rmse / total_symbols) << "\n";
    cout << "  MAE trung binh       : " << (total_mae / total_symbols) << "\n";
    cout << setprecision(2);
    cout << "  sMAPE trung binh     : " << (total_smape / total_symbols) << "%\n";
    cout << "  Dir. Acc trung binh  : " << (total_dir_acc / total_symbols) << "%\n";
    cout << setprecision(4);
    cout << "  Theil's U trung binh : " << (valid_theils > 0 ? (total_theils / valid_theils) : NAN) << "\n";

    return 0;
}