from flask import Flask, render_template, request
import pandas as pd
import numpy as np

app = Flask(__name__)

# =========================
# CELL 1 — LOAD DATA
# =========================
products = pd.read_csv("products.csv")
events = pd.read_csv("events.csv")
order_items = pd.read_csv("order_items.csv")
orders = pd.read_csv("orders.csv")
reviews = pd.read_csv("reviews.csv")
users = pd.read_csv("users.csv")

# Danh sách user_id có trong reviews (đảm bảo có dữ liệu rating)
USER_ID_LIST = sorted(reviews["user_id"].dropna().unique().tolist())

# =========================
# CELL 2 — GUEST RECOMMENDER
# =========================
def recommend_guest_top_rated(products_df, k=10):
    """
    Gợi ý cho khách vãng lai: Top-K sản phẩm có rating cao nhất.
    Nếu rating bằng nhau, ưu tiên price thấp hơn.
    """
    top = (products_df
           .dropna(subset=["rating"])
           .sort_values(["rating", "price"], ascending=[False, True])
           .head(k))
    return top[["product_id", "product_name", "category", "brand", "price", "rating"]].copy()

# =========================
# CELL 3 — RATING MATRIX
# =========================
ratings = reviews[["user_id", "product_id", "rating"]].dropna()
R = ratings.pivot_table(index="user_id", columns="product_id", values="rating")
mu = R.mean(axis=1)

# =========================
# CELL 4 — PEARSON SIM
# =========================
def pearson_sim(u, v, R, mu):
    """
    Pearson similarity trên các item cùng được đánh giá (>=2 item chung).
    Mean-centering để giảm thiên lệch "hào phóng" của user.
    """
    ru = R.loc[u]
    rv = R.loc[v]
    common = ru.notna() & rv.notna()
    if common.sum() < 2:
        return 0.0

    su = ru[common] - mu.loc[u]
    sv = rv[common] - mu.loc[v]
    denom = np.sqrt((su**2).sum()) * np.sqrt((sv**2).sum())
    if denom == 0:
        return 0.0
    return float((su * sv).sum() / denom)

# =========================
# CELL 5 — PREDICT (Eq. 2.4)
# =========================
def predict_user_based(u, j, R, mu, k=20, min_sim=-1.0):
    """
    Dự đoán r_hat(u,j) theo User-based Neighborhood CF (Aggarwal Eq. 2.4).
    Option A: min_sim=-1.0 để cho phép similarity âm.
    """
    if u not in R.index or j not in R.columns:
        return np.nan

    # Nếu đã rating rồi
    if pd.notna(R.loc[u, j]):
        return float(R.loc[u, j])

    candidates = R.index[R[j].notna()].tolist()
    if not candidates:
        return np.nan

    sims = []
    for v in candidates:
        if v == u:
            continue
        s = pearson_sim(u, v, R, mu)
        if s > min_sim:
            sims.append((v, s))

    if not sims:
        return float(mu.get(u, np.nan))

    sims.sort(key=lambda x: x[1], reverse=True)
    sims = sims[:k]

    num = 0.0
    den = 0.0
    for v, s in sims:
        num += s * (float(R.loc[v, j]) - float(mu.loc[v]))
        den += abs(s)

    if den == 0:
        return float(mu.loc[u])

    return float(mu.loc[u] + num / den)

# =========================
# CELL 6 — RECOMMEND REGISTERED (Option A + C)
# =========================
def recommend_registered_user(u, R, mu, products_df, k_rec=10, k_neighbors=20):
    """
    Top-K cho user đã đăng kí:
    - Option A: min_sim=-1.0 trong predict
    - Option C: tie-break khi pred_rating bằng nhau:
        1) ưu tiên products.rating cao
        2) ưu tiên price thấp
    """
    if u not in R.index:
        return recommend_guest_top_rated(products_df, k=k_rec)

    seen = set(R.columns[R.loc[u].notna()])
    candidates = [j for j in R.columns if j not in seen]

    preds = []
    for j in candidates:
        r_hat = predict_user_based(u, j, R, mu, k=k_neighbors, min_sim=-1.0)
        if not np.isnan(r_hat):
            preds.append((j, r_hat))

    if not preds:
        return recommend_guest_top_rated(products_df, k=k_rec)

    rating_map = products_df.set_index("product_id")["rating"].to_dict()
    price_map = products_df.set_index("product_id")["price"].to_dict()

    preds.sort(
        key=lambda x: (
            x[1],
            rating_map.get(x[0], -1.0),
            -price_map.get(x[0], 1e18)
        ),
        reverse=True
    )

    top_items = preds[:k_rec]
    out = pd.DataFrame(top_items, columns=["product_id", "pred_rating"])
    out = out.merge(products_df, on="product_id", how="left")

    return out[["product_id", "product_name", "category", "brand", "price", "rating", "pred_rating"]].copy()

# =========================
# CELL 7 — BOOLEAN ROUTING
# =========================
def recommend(is_registered, user_id=None, k=10):
    if not is_registered:
        return recommend_guest_top_rated(products, k=k)
    return recommend_registered_user(user_id, R, mu, products, k_rec=k, k_neighbors=20)

# =========================
# FLASK ROUTES
# =========================
@app.route("/", methods=["GET", "POST"])
def index():
    result_df = None
    error = None

    # default
    is_registered = False
    user_id = ""
    k = 10

    if request.method == "POST":
        try:
            mode = request.form.get("mode", "guest")  # "guest" or "registered"
            is_registered = (mode == "registered")

            user_id = (request.form.get("user_id") or "").strip()
            k_str = request.form.get("k") or "10"
            k = int(k_str)
            k = max(1, min(k, 50))  # giới hạn an toàn

            if is_registered and not user_id:
                raise ValueError("Chưa có user_id.")

            result_df = recommend(is_registered=is_registered, user_id=user_id, k=k)

        except Exception as e:
            error = str(e)

    # convert df -> list of dict for Jinja
    rows = None
    columns = None
    if result_df is not None:
        columns = list(result_df.columns)
        rows = result_df.to_dict(orient="records")

    return render_template(
        "index.html",
        rows=rows,
        columns=columns,
        error=error,
        is_registered=is_registered,
        user_id=user_id,
        k=k,
        user_ids=USER_ID_LIST
    )

if __name__ == "__main__":
    # Debug=True để dev; khi deploy production thì tắt debug
    app.run(host="0.0.0.0", port=5001, debug=True)
