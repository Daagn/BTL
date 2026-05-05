# Dự đoán giá nhà Hà Nội với AI (HouseAI)

Dự án ứng dụng học máy (Machine Learning) để dự đoán giá bất động sản tại Hà Nội dựa trên các đặc trưng như diện tích, số phòng ngủ, vị trí và nhiều yếu tố khác.

## Cấu trúc thư mục

```text
BTL_TTNT_FN-main/
├── README.md                           (Hướng dẫn dự án)
├── requirements.txt                    (Các thư viện cần thiết)
├── .gitignore
├── data/
│   └── VN_housing_dataset.csv          (Dữ liệu gốc)
├── models/
│   └── linear_regression_backend.pkl   (Mô hình đã huấn luyện)
├── backend/
│   ├── app.py                          (Flask API server)
│   ├── train.py                        (Script huấn luyện mô hình)
│   ├── model.py                        (Định nghĩa các lớp Custom Models)
│   ├── data_processing.py              (Xử lý, làm sạch dữ liệu)
│   ├── evaluation.py                   (Các hàm đánh giá mô hình)
│   └── getdata.py                      (Script thu thập dữ liệu - nếu có)
└── frontend/
    ├── index.html                      (Giao diện người dùng chính)
    ├── css/
    │   └── style.css                   (File định dạng giao diện)
    └── js/
        └── script.js                   (Logic gọi API và hiển thị kết quả)
```

## Yêu cầu môi trường

- Python 3.8+
- Cài đặt các thư viện thông qua `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Hướng dẫn chạy dự án

### 1. Huấn luyện mô hình (Training)
Nếu bạn muốn huấn luyện lại mô hình hoặc chạy lần đầu để tạo file `linear_regression_backend.pkl`, hãy chạy lệnh:

```bash
python backend/train.py
```
> *Lưu ý: Dữ liệu (dataset) cần được đặt đúng đường dẫn trong thư mục `data/VN_housing_dataset.csv`.*

### 2. Khởi chạy Server (Backend API)
Để khởi chạy API Server (Flask):

```bash
python backend/app.py
```
API sẽ chạy tại địa chỉ: `http://localhost:5000`

### 3. Khởi chạy Giao diện (Frontend)
Bạn có thể mở trực tiếp file `frontend/index.html` trên trình duyệt hoặc sử dụng Live Server extension trên VSCode.
Hoặc sử dụng một HTTP server đơn giản:

```bash
python -m http.server 8000 -d frontend
```
Sau đó truy cập vào `http://localhost:8000` để sử dụng ứng dụng.
