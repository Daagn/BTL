import sys
import math
import numpy as np
import joblib
import re
import os
from flask import Flask, request, jsonify, Response
import json as _json
from flask_cors import CORS
from sklearn.preprocessing import PolynomialFeatures

# Fix encoding on Windows console
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        pass

# ─────────────────────────────────────────────
#  Khoi tao Flask app
# ─────────────────────────────────────────────
app = Flask(__name__)
app.json.ensure_ascii = False         # BUG FIX: trả về UTF-8 thực (không escape tiếng Việt)
CORS(app, resources={r"/*": {"origins": "*"}})  # Cho phép frontend (HTML/JS) gọi API từ mọi origin


def utf8_json(data: dict, status: int = 200) -> Response:
    """Trả về JSON response với encoding UTF-8 thực (không \\uXXXX escape)."""
    body = _json.dumps(data, ensure_ascii=False, indent=2)
    return Response(body, status=status, mimetype="application/json; charset=utf-8")

# ─────────────────────────────────────────────
#  Load model khi server khởi động
# ─────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../models/linear_regression_backend.pkl")

try:
    data = joblib.load(MODEL_PATH)
    LINEAR_W      = data["custom_linear_model"]["w"]
    LINEAR_B      = data["custom_linear_model"]["b"]
    LOGISTIC_W    = data["custom_logistic_model"]["w"]
    LOGISTIC_B    = data["custom_logistic_model"]["b"]
    SCALER        = data["scaler"]
    FEATURE_COLS  = data["feature_columns"]          # tên cột sau PolynomialFeatures
    print(f"[OK] Load model thanh cong tu '{MODEL_PATH}'")
    print(f"     So feature (poly): {len(FEATURE_COLS)}")
except FileNotFoundError:
    raise RuntimeError(
        f"Khong tim thay file model '{MODEL_PATH}'. "
        "Hay chay main.py de train va export model truoc."
    )
except KeyError as e:
    raise RuntimeError(f"File model thieu key: {e}. Hay export lai bang main.py.")

# Tính toán số lượng feature cơ bản từ n_poly:

N_POLY = len(FEATURE_COLS)
N_BASE = round((-3 + math.sqrt(9 + 8 * N_POLY)) / 2)
# Pre-fit a PolynomialFeatures transformer at import time (avoids per-request overhead)
_POLY = PolynomialFeatures(degree=2, include_bias=False)
_POLY.fit(np.zeros((1, N_BASE)))
print(f"[OK] N_BASE={N_BASE}, N_POLY_CHECK={_POLY.transform(np.zeros((1,N_BASE))).shape[1]}")


# ─────────────────────────────────────────────
#  Ham helper noi bo
# ─────────────────────────────────────────────

def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -250, 250)
    return 1.0 / (1.0 + np.exp(-z))


def _linear_predict(X_scaled: np.ndarray) -> np.ndarray:
    """Dự đoán giá (triệu/m²) bằng Custom Linear Regression."""
    return np.dot(X_scaled, LINEAR_W) + LINEAR_B


def _logistic_predict_proba(X_scaled: np.ndarray) -> np.ndarray:
    """Xác suất thuộc nhóm 'Giá cao' bằng Custom Logistic Regression."""
    return _sigmoid(np.dot(X_scaled, LOGISTIC_W) + LOGISTIC_B)


def _build_raw_features(inp: dict) -> np.ndarray:
    """
    Chuyen input JSON sang vector dac trung tho (truoc scaling).
    Thu tu phai khop voi pipeline trong data_processing.prepare_training_data().

    12 dac trung tho (truoc PolynomialFeatures degree=2):
        0  So phong ngu
        1  So tang
        2  Dien tich
        3  Nam
        4  Thang
        5  Dien_tich_Binh_phuong
        6  Tong_dien_tich_san
        7  Dien_tich_Log
        8  Loai hinh nha o_TE
        9  Giay to phap ly_TE
        10 Quan_TE
        11 Huyen_TE
    NOTE: Duong_Pho_TE bi loai khoi model (bo loc nhieu manh trong preprocess_data)
          Ngay_trong_thang bi loai do tuong quan yeu
    """
    so_phong_ngu = float(inp["so_phong_ngu"])
    so_tang      = float(inp["so_tang"])
    dien_tich    = float(inp["dien_tich"])
    nam          = float(inp.get("nam", 2024))
    thang        = float(inp.get("thang", 1))

    dt_binh_phuong = dien_tich ** 2
    tong_dt_san    = dien_tich * so_tang
    dt_log         = np.log1p(dien_tich)

    loai_hinh_te = float(inp.get("loai_hinh_te", 50.0))
    giay_to_te   = float(inp.get("giay_to_te",   50.0))
    quan_te      = float(inp.get("quan_te",       50.0))
    huyen_te     = float(inp.get("huyen_te",      50.0))

    base = [
        so_phong_ngu, so_tang, dien_tich,
        nam, thang,
        dt_binh_phuong, tong_dt_san, dt_log,
        loai_hinh_te, giay_to_te, quan_te, huyen_te,
    ]

    # Neu model duoc train voi nhieu hon 12 base features, them Duong_Pho_TE
    if N_BASE > 12:
        duong_pho_te = float(inp.get("duong_pho_te", 50.0))
        base.append(duong_pho_te)

    return np.array(base[:N_BASE], dtype=float)


def _validate_input(inp: dict) -> list[str]:
    """Kiểm tra và trả về danh sách lỗi (rỗng = hợp lệ)."""
    errors = []

    required = ["so_phong_ngu", "so_tang", "dien_tich"]
    for field in required:
        if field not in inp:
            errors.append(f"Thiếu trường bắt buộc: '{field}'")
            continue
        try:
            val = float(inp[field])
        except (ValueError, TypeError):
            errors.append(f"'{field}' phải là số, nhận được: {inp[field]!r}")
            continue

        # Giới hạn hợp lý
        if field == "so_phong_ngu" and not (1 <= val <= 12):
            errors.append(f"'so_phong_ngu' phải từ 1–12, nhận được {val}")
        if field == "so_tang" and not (1 <= val <= 20):
            errors.append(f"'so_tang' phải từ 1–20, nhận được {val}")
        if field == "dien_tich" and not (10 <= val <= 200):
            errors.append(f"'dien_tich' phải từ 10–200 m², nhận được {val}")

    # Kiểm tra các trường tuỳ chọn nếu được cung cấp
    optional_numeric = [
        ("nam", 2000, 2030),
        ("thang", 1, 12),
        ("ngay_trong_thang", 1, 31),
        ("loai_hinh_te", 0, 1e8),
        ("giay_to_te", 0, 1e8),
        ("quan_te", 0, 1e8),
        ("huyen_te", 0, 1e8),
        ("duong_pho_te", 0, 1e8),
    ]
    for field, lo, hi in optional_numeric:
        if field in inp:
            try:
                val = float(inp[field])
                if not (lo <= val <= hi):
                    errors.append(f"'{field}' phải trong khoảng [{lo}, {hi}], nhận được {val}")
            except (ValueError, TypeError):
                errors.append(f"'{field}' phải là số, nhận được: {inp[field]!r}")

    return errors


# ─────────────────────────────────────────────
#  Endpoints
# ─────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    """Health check — kiểm tra server đang chạy."""
    return utf8_json({
        "status": "ok",
        "message": "Flask House Price Prediction API đang hoạt động.",
        "endpoints": {
            "POST /predict": "Dự đoán giá nhà",
            "GET  /health" : "Kiểm tra trạng thái server"
        }
    })


@app.route("/health", methods=["GET"])
def health():
    """Trả về trạng thái server và thông tin model."""
    return utf8_json({
        "status": "healthy",
        "model_loaded": True,
        "n_features_poly": int(len(FEATURE_COLS)),
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Nhận POST request với JSON body, trả về kết quả dự đoán.

    Request body (JSON):
    {
        "so_phong_ngu"   : <int>   1–12        (bắt buộc),
        "so_tang"        : <int>   1–20        (bắt buộc),
        "dien_tich"      : <float> 10–200 m²  (bắt buộc),
        "nam"            : <int>   mặc định 2024  (tuỳ chọn),
        "thang"          : <int>   1–12        (tuỳ chọn),
        "ngay_trong_thang": <int>  1–31        (tuỳ chọn),
        "loai_hinh_te"   : <float> target-enc của loại hình nhà ở   (tuỳ chọn),
        "giay_to_te"     : <float> target-enc của giấy tờ pháp lý   (tuỳ chọn),
        "quan_te"        : <float> target-enc của Quận               (tuỳ chọn),
        "huyen_te"       : <float> target-enc của Huyện              (tuỳ chọn),
        "duong_pho_te"   : <float> target-enc của Đường/Phố          (tuỳ chọn)
    }

    Response (JSON):
    {
        "success"         : true,
        "predicted_price" : <float>  (triệu đồng/m²),
        "price_category"  : "Giá cao" | "Giá thấp",
        "high_price_proba": <float>  (xác suất thuộc nhóm giá cao, 0–1),
        "input_received"  : { ... }
    }
    """
    # 1. Lấy JSON từ request
    if not request.is_json:
        return utf8_json({
            "success": False,
            "error"  : "Content-Type phải là 'application/json'."
        }, 415)

    inp = request.get_json(silent=True)
    if inp is None:
        return utf8_json({
            "success": False,
            "error"  : "Body JSON không hợp lệ hoặc rỗng."
        }, 400)

    # 2. Validate input
    errors = _validate_input(inp)
    if errors:
        return utf8_json({
            "success": False,
            "error"  : "Dữ liệu đầu vào không hợp lệ.",
            "details": errors
        }, 422)

    # 3. Xây dựng vector đặc trưng thô
    try:
        X_raw = _build_raw_features(inp).reshape(1, -1)
    except Exception as exc:
        return utf8_json({
            "success": False,
            "error"  : f"Lỗi khi xây dựng vector đặc trưng: {exc}"
        }, 500)

    # 4. Apply PolynomialFeatures (degree=2, no bias) - matches training pipeline
    try:
        X_poly = _POLY.transform(X_raw)
        expected = len(FEATURE_COLS)
        actual   = X_poly.shape[1]
        if actual != expected:
            return utf8_json({
                "success": False,
                "error"  : (
                    f"Số cột sau PolynomialFeatures không khớp: "
                    f"model cần {expected}, nhận được {actual}."
                )
            }, 500)
    except Exception as exc:
        return utf8_json({
            "success": False,
            "error"  : f"Lỗi PolynomialFeatures: {exc}"
        }, 500)

    # 5. Scale
    try:
        X_scaled = SCALER.transform(X_poly)
    except Exception as exc:
        return utf8_json({
            "success": False,
            "error"  : f"Lỗi StandardScaler: {exc}"
        }, 500)

    # 6. Dự đoán
    try:
        price_pred   = float(_linear_predict(X_scaled)[0])
        high_proba   = float(_logistic_predict_proba(X_scaled)[0])
        price_label  = "Giá cao" if high_proba >= 0.5 else "Giá thấp"

        # Giá không thể âm — clip về 0 nếu xảy ra
        price_pred = max(price_pred, 0.0)
    except Exception as exc:
        return utf8_json({
            "success": False,
            "error"  : f"Lỗi khi chạy dự đoán: {exc}"
        }, 500)

    # 7. Trả kết quả
    return utf8_json({
        "success"          : True,
        "predicted_price"  : round(price_pred, 4),
        "price_category"   : price_label,
        "high_price_proba" : round(high_proba, 4),
        "input_received"   : inp
    })


# ─────────────────────────────────────────────
#  Error handlers tổng quát
# ─────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    return utf8_json({"success": False, "error": "Endpoint không tồn tại."}, 404)


@app.errorhandler(405)
def method_not_allowed(e):
    return utf8_json({"success": False, "error": "HTTP method không được hỗ trợ."}, 405)


@app.errorhandler(500)
def internal_error(e):
    return utf8_json({"success": False, "error": "Lỗi server nội bộ."}, 500)


# ─────────────────────────────────────────────
#  Chạy server
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print(" Flask House Price API - Thanh vien 3")
    print(" Endpoint: POST http://localhost:5000/predict")
    print("=" * 55)
    app.run(debug=False, host="0.0.0.0", port=5000)
