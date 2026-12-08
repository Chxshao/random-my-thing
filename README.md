# Fraud Detection

Ứng dụng nghiên cứu phát hiện giao dịch đáng ngờ trên bộ dữ liệu PaySim. Project gồm giao diện Streamlit, REST API FastAPI, pipeline huấn luyện và các notebook phân tích. Giao diện hỗ trợ giải thích SHAP, dự đoán CSV/Excel và định dạng số tiền theo nhóm hàng nghìn. Phần mobile và mô phỏng luồng giao dịch đã được gỡ bỏ.

## Cấu trúc

```text
fraud_detection_app/
├── app.py                 # Giao diện Streamlit
├── src/
│   ├── api.py              # REST API
│   ├── history.py          # Lịch sử phân tích cục bộ
│   ├── predict.py          # Nạp model và suy luận
│   ├── preprocessing.py   # Feature engineering dùng chung
│   └── train_models.py    # Huấn luyện và đánh giá
├── data/                   # CSV PaySim
├── models/                 # Model, threshold và báo cáo
│   └── archive/            # Artifact feature v3 cũ, chỉ để đối chiếu
├── notebooks/              # Thực nghiệm
└── tests/                  # Kiểm thử preprocessing
```

## Notebook thuyết minh đồ án

Notebook tổng hợp kiến trúc, sơ đồ luồng, biểu đồ dữ liệu và kết quả mô hình:

- `notebooks/06_project_presentation.ipynb`

## Cài đặt

Chạy trong thư mục `fraud_detection_app`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Đặt `PS_20174392719_1491204439457_log.csv` vào `data/`. Cột nhãn `isFraud` chỉ cần thiết khi huấn luyện.

## Huấn luyện và đánh giá

```powershell
python -m src.train_models --rows auto
```

Lệnh lấy mẫu ngẫu nhiên có phân tầng trên toàn CSV, giữ đủ mẫu gian lận rồi lấy mẫu giao dịch thường. Mức dòng được tự giới hạn theo RAM; `--rows` đặt mức tối đa, `--first-rows` chọn phần đầu file. Dùng `--model-dir` để lưu vào một thư mục khác.

Pipeline huấn luyện Isolation Forest, Random Forest, XGBoost, ANN và Autoencoder. Feature version 4 không đưa quy tắc `oldbalanceOrg == amount && newbalanceOrig == 0` vào đầu vào mô hình. Các mô hình anomaly được đánh giá bằng score của chính chúng; kết quả không bị thay bằng rule thủ công. Ngưỡng được chọn trên validation; báo cáo test tách riêng để đánh giá cuối.

Artifact bao gồm threshold và metadata từng model, scaler, tên feature, `metrics.csv/json`, `consensus_metrics.json`, `recommendation.json` và `training_manifest.json`. Model được đề xuất theo PR-AUC validation có trọng số theo tỷ lệ lớp nguồn. Xác minh hash dữ liệu, mã nguồn và artifact bằng:

```powershell
python -m src.verify_training
```

Metric trên PaySim không đảm bảo hiệu quả trên giao dịch thật. Dữ liệu huấn luyện được lấy mẫu để vừa RAM; cần đánh giá trên nguồn dữ liệu độc lập và theo thời gian trước khi sử dụng nghiệp vụ. Không dùng tỷ lệ cảnh báo thay cho tỷ lệ gian lận thực tế.

## Chạy ứng dụng web

```powershell
python -m streamlit run app.py
```

Giao diện cần đủ 5 model trong `models/`. Kết luận tổng hợp hiện dựa trên đa số: ít nhất 3/5 model đánh dấu. Đây là tín hiệu cần rà soát, không phải kết luận xác nhận gian lận.

Trong mục **Tải file**, tải lên CSV/Excel tối đa 1.000 dòng với các cột đầu vào phía dưới, rồi tải kết quả CSV. Khi có cảnh báo đồng thuận trong mục **Kiểm tra giao dịch**, phần giải thích SHAP hiển thị các feature làm điểm của model được đề xuất tăng hoặc giảm. Dataset không có tuổi tài khoản nhận nên hệ thống không thể dùng yếu tố đó làm lý do. Ngày hiển thị theo `DD/MM/YY`; số tiền dùng dấu chấm phân cách hàng nghìn. Giá trị được chuyển về số trước khi đưa vào model.

## Chạy API

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Mở `/docs` để xem API. Có thể đặt `FRAUD_CORS_ORIGINS` thành danh sách origin phân tách bằng dấu phẩy khi cần gọi API từ giao diện khác. Không mở API demo ra mạng công cộng nếu chưa bổ sung xác thực và bảo vệ phù hợp.

## Đầu vào mô hình

Các trường cần có: `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`. `type` nhận `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT` hoặc `TRANSFER`. `step`, mã tài khoản và `isFlaggedFraud` không được dùng làm feature. Giá trị tiền giữ nguyên theo đơn vị PaySim; giao diện không chọn hay quy đổi tiền tệ.
