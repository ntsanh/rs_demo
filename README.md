# E-commerce Recommender System (Demo)

## Giới thiệu
Dự án xây dựng hệ thống gợi ý sản phẩm cho thương mại điện tử, phục vụ hai nhóm người dùng:
- **Khách vãng lai (Guest)**: gợi ý sản phẩm có rating cao nhất.
- **Khách đã đăng ký (Registered)**: gợi ý cá nhân hóa bằng User-based Collaborative Filtering.

Hệ thống được hiện thực bằng Python, thử nghiệm trên JupyterLab và triển khai demo bằng Flask.

---

## Phương pháp sử dụng
- **Guest**: Popularity-based recommendation (Top-rated products).
- **Registered**: User-based Collaborative Filtering  
  - Pearson correlation (mean-centered)
  - Dự đoán rating theo Equation (2.4) – Aggarwal
  - Xếp hạng Top-K, có tie-break theo rating sản phẩm và giá.

---

## Dữ liệu
Sử dụng bộ dữ liệu thương mại điện tử gồm:
- `products.csv`
- `reviews.csv`
- `users.csv`
- `events.csv`
- `orders.csv`
- `order_items.csv`

Trong đó, `products.csv` và `reviews.csv` là hai bảng chính cho hệ thống gợi ý.

---

## Công nghệ
- Python
- Pandas, NumPy
- JupyterLab (phân tích và xây dựng mô hình)
- Flask (web demo)

---

## Chạy demo Flask
```bash
pip install flask pandas numpy
python app.py
