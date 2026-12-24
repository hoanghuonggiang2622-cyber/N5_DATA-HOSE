<div align="center">

# 📈 N5_DATA-HOSE — Tối ưu hóa Danh mục Đầu tư với Bollinger Bands & ADX

**Hệ thống Backtest, Tối ưu hóa Danh mục Top 5 & Trực quan hóa Chiến lược Định lượng trên 99 cổ phiếu sàn HOSE (2020–2023)**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/python/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Ledoit--Wolf-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/HOSE%20Data-99%20Stocks%20%2B%20VNINDEX-0284C7?style=for-the-badge)](https://github.com/t162003-lab/BTN5-BollingerBands-HOSE)

[✨ Tính năng](#-tính-năng-web-app) • [🧭 Kiến trúc](#-kiến-trúc--luồng-xử-lý) • [📊 Kết quả nổi bật](#-kết-quả-thực-nghiệm-nổi-bật) • [🧮 Phương pháp luận](#-phương-pháp-luận--công-thức) • [🚀 Cài đặt & Deploy](#-cài-đặt--triển-khai)

</div>

---

## 🎯 Giới thiệu & Câu hỏi nghiên cứu

Repository này chứa mã nguồn ứng dụng **Streamlit** phục vụ **trình bày kết quả nghiên cứu định lượng** và **tối ưu hóa danh mục đầu tư** dựa trên bộ dữ liệu lịch sử **99 cổ phiếu sàn HOSE + chỉ số VNINDEX** (`2020-01-02 → 2023-12-29`, tổng cộng `100.000` dòng / `1.000` phiên giao dịch).

> **Câu hỏi trọng tâm:**
> 1. *Chiến lược giao dịch **Bollinger Bands thuần** có vượt được **Buy & Hold** trên cổ phiếu Việt Nam hay không?*
> 2. *Khi bổ sung bộ lọc xu hướng **ADX(14)** và mở rộng thành **danh mục Top 5 cổ phiếu Minimum Variance** tái cân bằng hằng tháng, hiệu quả có cải thiện so với chiến lược đối chứng **RSI + MACD** và chỉ số **VNINDEX**?*

---

## ✨ Tính năng Web App

Ứng dụng được thiết kế gồm **5 tab tương tác**, tải dữ liệu tự động từ GitHub (có retry + CDN dự phòng + cache tạm) và **không cần upload kèm file dữ liệu**:

| Tab | Tên phân khu | Chức năng chính |
| :---: | :--- | :--- |
| **1** | **🧭 Chiến lược** | Chiến lược trong 5 bước, sơ đồ từ 99 mã đến danh mục, quy tắc mua/giữ/bán, ba kiểu giá đi trong dải Bollinger, so sánh ngưỡng ADX `20/25/35/45/55/tắt` và công thức chi tiết. |
| **2** | **🔬 Phân bổ vốn** | Soi từng tháng trong 44 tháng: phễu lọc 99 mã, mã giữ/mua/chốt lời/bị ADX chặn hoặc ép bán, **đường biên hiệu quả Markowitz**, đồ thị từng mã quanh ngày tín hiệu; cơ cấu cổ phiếu và tiền mặt, vòng quay vốn so với RSI+MACD. |
| **3** | **📊 Hiệu quả** | `Equity Curve` & `Drawdown`, bản đồ rủi ro và lợi suất, bảng **Beta, Sharpe, Treynor, Alpha Jensen (p-value), Information Ratio**, bảng tổng hợp 3 kỳ, xuất Excel; chỉnh tham số và chạy **Full Grid Search**. |
| **4** | **📈 Từng cổ phiếu** | 99 mã HOSE (mặc định `ACB`): nến + Bollinger + ADX, tô đỏ vùng giảm mạnh và đánh dấu lệnh mua bị ADX chặn; lưới `234` tổ hợp, độ nhạy `5×5`, Walk-Forward 6 folds; đối chứng nhiều mã. |
| **5** | **🛡️ Kiểm định & Hạn chế** | Walk-Forward 18 tháng (`07/2022–12/2023`), độ nhạy phí `0% → 0.5%`, kiểm thử chống nhìn tương lai, hạn chế của mô hình và kiểm toán dữ liệu. |

---

## 🧭 Kiến trúc & Luồng xử lý

```mermaid
flowchart LR
    A["Dữ liệu OHLCV HOSE<br/>(99 mã + VNINDEX)"] --> B["Chuẩn hóa & Làm sạch<br/>(Giá điều chỉnh, 60p warm-up)"]
    B --> C["Chỉ báo kỹ thuật<br/>(BB, %B, ADX(14), +DI/−DI)"]
    C --> D["Lọc & Chấm điểm cuối tháng<br/>(Bỏ 20% thanh khoản thấp,<br/>né giảm mạnh ADX)"]
    D --> E["Chọn Top 5 & Giữ mã mạnh<br/>(Giảm vòng quay & phí)"]
    E --> F["Tối ưu Minimum Variance<br/>(Ledoit–Wolf + SLSQP, ≤30%/mã)"]
    F --> G["Mô phỏng khớp mở cửa t+1<br/>(Phí 0.15%/chiều, Long Only)"]
    G --> H["Kiểm định ngoài mẫu<br/>(Valid 2022 · Test 2023 · WFO 18T)"]
```

---

## 📊 Kết quả thực nghiệm nổi bật

> Giả định chuẩn: Vốn ban đầu **`1,000,000`**, giá điều chỉnh (`adj_*`), phí **`0.15%/chiều`**, khớp lệnh **giá mở cửa phiên `t+1`**, lãi suất phi rủi ro `rf = 0%`.

### 1. Danh mục Top 5 cổ phiếu HOSE (99 mã, tái cân bằng hằng tháng)

Tham số chọn theo quy tắc `min(Sharpe Training, Sharpe Validation)`:
- **BB + ADX:** `bb_window = 20`, `bb_std = 1.0`, `adx_threshold = 45`, `w_bb = 1.0`
- **RSI + MACD (đối chứng):** `rsi_period = 14`, `macd = (12, 26, 9)`, `w_rsi = 0.5`

| Giai đoạn | Chỉ tiêu | BB+ADX – Min Variance | BB+ADX – Chia đều | RSI+MACD – Min Variance | VNINDEX (Mua & Giữ) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Training**<br/>*(04/2020–12/2021)* | Total Return / Sharpe<br/>Max Drawdown / Vòng quay | `+211.53%` / `2.65`<br/>`-15.54%` / `86.49%` | `+215.17%` / `2.57`<br/>`-18.40%` / `70.56%` | `+308.81%` / `2.79`<br/>`-27.18%` / `149.86%` | `+112.85%` / `2.25`<br/>`-14.26%` / `—` |
| **Validation**<br/>*(01/2022–12/2022)* | Total Return / Sharpe<br/>Max Drawdown / Vòng quay | **`-7.57%`** / `-0.14`<br/>`-33.50%` / `71.00%` | `-25.74%` / `-0.74`<br/>`-46.38%` / `51.65%` | `-16.51%` / `-0.33`<br/>`-30.15%` / `122.88%` | `-34.18%` / `-1.58`<br/>`-40.34%` / `—` |
| **Testing (Ngoài mẫu)**<br/>*(01/2023–12/2023)* | Total Return / Sharpe<br/>Max Drawdown / Vòng quay | **`+21.66%`** / **`0.87`**<br/>`-27.94%` / **`93.07%`** | **`+29.73%`** / **`1.08`**<br/>`-28.17%` / `85.46%` | `+12.10%` / `0.55`<br/>`-19.32%` / `156.45%` | `+7.92%` / `0.55`<br/>`-17.45%` / `—` |

**Walk-Forward 18 tháng ngoài mẫu (`07/2022–12/2023`):**

| Giai đoạn Testing | BB+ADX – Min Variance | RSI+MACD – Min Variance | VNINDEX (Mua & Giữ) |
| :--- | :---: | :---: | :---: |
| `07/2022 – 12/2022` | **`-3.22%`** | `-7.51%` | `-16.25%` |
| `01/2023 – 06/2023` | `+10.79%` | **`+19.69%`** | `+6.99%` |
| `07/2023 – 12/2023` | `-5.77%` | `-3.69%` | **`+0.09%`** |
| **Nối chuỗi 18 tháng** | **`+1.03%`** *(Sharpe `0.15`, MaxDD `-31.97%`)* | **`+6.61%`** *(Sharpe `0.29`, MaxDD `-26.56%`)* | **`-10.32%`** *(Sharpe `-0.26`, MaxDD `-29.25%`)* |

> Danh mục **BB+ADX** vượt **VNINDEX** ở cả `Testing 2023` (`+21.66%` vs `+7.92%`) lẫn `Walk-Forward 18 tháng` (`+1.03%` vs `-10.32%`, thắng `2/3` giai đoạn) và có vòng quay vốn thấp hơn gần **40%** so với `RSI+MACD` (`93.07%` vs `156.45%/tháng`).

**Chỉ tiêu theo rủi ro (CAPM, so với VNINDEX, `rf = 0%`) – BB+ADX Min Variance:**

| Kỳ | Beta | Treynor | Alpha Jensen (%/năm) | p-value |
| :--- | :---: | :---: | :---: | :---: |
| Training | `0.93` | `0.737` | `+24.53` | `0.070` |
| Validation | `0.88` | `-0.046` | `+28.40` | `0.112` |
| Testing | `1.30` | `0.181` | `+6.47` | `0.679` |
| Walk-Forward 18 tháng | `0.93` | `0.036` | `+5.07` | `0.645` |

Alpha dương nhưng chưa kỳ nào đạt mức ý nghĩa 5%, nên chưa đủ cơ sở để bác bỏ thị trường hiệu quả dạng yếu.

**Vì sao dùng ngưỡng ADX 45 thay vì 25 như sách:**

| Ngưỡng ADX | Lượt chặn mua / ép bán | Training | Validation | Testing |
| :---: | :---: | :---: | :---: | :---: |
| `25` | 215 / 39 | `+72.19%` | `-44.38%` | `+20.23%` |
| **`45`** | 30 / 4 | `+211.53%` | **`-7.57%`** | `+21.66%` |
| Tắt ADX | 0 / 0 | `+235.95%` | `-31.67%` | `+13.19%` |

Ngưỡng 45 được chọn bằng chính Training và Validation, nên hai kỳ này đẹp hơn thực tế.

### 2. Phân tích đơn mã `ACB` & Đối chứng đa mã

| Chiến lược (Đơn mã `ACB`) | Training (`2020–2021`) | Validation (`2022`) | Testing (`2023`) | Testing MaxDD |
| :--- | :---: | :---: | :---: | :---: |
| `BB chuẩn (20, 2.0)` | `+37.58%` | `-8.46%` | `+6.33%` | `-7.46%` |
| `BB tối ưu (24, 1.25)` | `+77.03%` | **`+0.62%`** | `+15.94%` | **`-5.88%`** |
| `BB + ADX (18, 1.25, ADX ≥ 35)` | `+58.95%` | `-2.95%` | **`+19.04%`** | `-6.96%` |
| `Buy & Hold (ACB)` | **`+192.38%`** | `-20.68%` | **`+25.68%`** | `-13.52%` |

- **Đối chứng 5 mã (`ACB, FPT, VNM, HPG, SSI` — Testing 2023):** `Buy & Hold` thắng lợi nhuận ở **`5/5` mã** (TB `+36.13%` vs BB tối ưu `+7.34%` vs BB mặc định `+3.74%`), nhưng **BB tối ưu giảm Max Drawdown ở `5/5` mã** và vượt `BB(20, 2)` ở **`4/5` mã**.
- **Tác dụng riêng của ADX trên `ACB`** (so với chính `BB(18, 1.25)` không lọc): năm 2022 Max Drawdown giảm từ `-28.99%` còn `-16.93%`, đổi lại lợi nhuận từ `-1.42%` xuống `-2.95%`; năm 2023 không đổi (`+19.04%`).
- **Nguồn tham số đơn mã:** với cấu hình mặc định, 5 mã trên dùng tham số của notebook (Hyperopt 100 lượt). Khi đổi phí, vốn, kỳ thời gian hoặc dữ liệu, app tự quét đủ `234` tổ hợp nên tham số có thể khác.

---

## 🧮 Phương pháp luận & Công thức

1. **Bollinger Bands & `%B`:**
   $$\text{Middle}_t = \text{SMA}_n(\text{Close}_t), \quad \text{Upper/Lower}_t = \text{Middle}_t \pm k \cdot \sigma_n(\text{ddof}=0)$$
   $$\%B_t = \frac{\text{Close}_t - \text{Lower}_t}{\text{Upper}_t - \text{Lower}_t}$$
2. **Bộ lọc xu hướng `ADX(14)` (Wilder smoothing $\alpha = 1/14$):**
   - Trạng thái *xu hướng giảm mạnh*: $\text{ADX}_t \ge \text{adx\_threshold}$ và $-\text{DI}_t > +\text{DI}_t$.
   - Khóa lệnh mua mới và kích hoạt tín hiệu bán cắt lỗ khi điều kiện này xảy ra.
3. **Chấm điểm chọn danh mục Top N cuối tháng:**
   - Lọc: đủ 60 phiên lợi suất, bỏ `20%` cổ phiếu có trung vị giá trị giao dịch (`Close × Volume`) thấp nhất, $0 < \%B < 0.5$ và không giảm mạnh theo `ADX`.
   - Điểm xếp hạng: $\text{Score} = w_{bb} \cdot \text{rank}(1 - \%B) + (1 - w_{bb}) \cdot \text{rank}(+\text{DI} - -\text{DI})$.
4. **Phân bổ tỷ trọng Minimum Variance:**
   $$\min_{w} \; w^\top \Sigma_{\text{LW}} w \quad \text{s.t.} \quad \sum_i w_i = \min(1, N \cdot w_{\max}), \quad 0 \le w_i \le 0.30$$
   với $\Sigma_{\text{LW}}$ là ma trận hiệp phương sai thu nhỏ **Ledoit–Wolf** ước lượng trên 60 phiên gần nhất, giải bằng **SLSQP**.
5. **Chỉ tiêu theo rủi ro (hồi quy CAPM theo ngày):**
   $$R_p - R_f = \alpha + \beta (R_m - R_f) + \varepsilon, \quad \text{Sharpe} = \frac{R_p - R_f}{\sigma_p}, \quad \text{Treynor} = \frac{R_p - R_f}{\beta_p}$$
6. **Kiểm định độ tin cậy:**
   - Chừa **60 phiên đầu năm 2020** làm warm-up chung tránh *warm-up alignment bias*.
   - Có sẵn nút **Causality / Look-Ahead Test** làm nhiễu toàn bộ dữ liệu sau ngày cắt và kiểm chứng quyết định trước ngày cắt không đổi.
   - Đã đối chiếu khớp **100%** các chỉ tiêu đơn mã (`Backtesting.py 0.6.6`) và danh mục Top 5 với notebook gốc.

---

## 📁 Cấu trúc thư mục

Repository gọn nhẹ, chỉ gồm đúng **3 file** cần thiết để triển khai:

```text
N5_DATA-HOSE/
├── app.py              # Toàn bộ mã nguồn Web App Streamlit (5 tab + động cơ backtest/tối ưu)
├── requirements.txt    # Danh sách thư viện gọn nhẹ, tương thích Streamlit Cloud
└── README.md           # Tài liệu dự án & hướng dẫn triển khai
```

---

## 🚀 Cài đặt & Triển khai

### 1. Chạy trên máy cá nhân (Local)

```bash
git clone https://github.com/hoanghuonggiang2622-cyber/N5_DATA-HOSE.git
cd N5_DATA-HOSE
pip install -r requirements.txt
streamlit run app.py
```

Ứng dụng sẽ tự động mở tại `http://localhost:8501`.

### 2. Deploy miễn phí lên Streamlit Community Cloud

1. Truy cập [share.streamlit.io](https://share.streamlit.io) và đăng nhập bằng GitHub.
2. Bấm **Create app** → chọn:
   - **Repository:** `hoanghuonggiang2622-cyber/N5_DATA-HOSE`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Bấm **Deploy!** — hệ thống tự cài thư viện, tải dữ liệu `HOSE_2020_2023.csv.gz` (qua 3 nguồn dự phòng: `GitHub raw` → `jsDelivr CDN` → `GitHub blob`) và khởi chạy sau ~1–2 phút.

---

## ⚠️ Giả định & Hạn chế thực tế

- Chưa mô phỏng **lô giao dịch 100 cổ phiếu**, chu kỳ thanh toán **T+2.5**, biên độ **trần/sàn** và trượt giá (*slippage*).
- Danh sách 99 mã có thể tồn tại **survivorship bias** (thiếu các mã đã hủy niêm yết trong giai đoạn 2020–2023).
- `VNINDEX` là chỉ số tham chiếu, không thể mua trực tiếp như một cổ phiếu.
- Thuế bán chứng khoán `0.1%` chưa tách riêng khỏi phí giao dịch; `Rf` mặc định `0%` để đồng bộ với bài mẫu, chỉnh được ở thanh bên.
- Khi nối chuỗi Walk-Forward, mỗi giai đoạn bắt đầu từ tiền mặt nên chưa tính chi phí bán lại toàn bộ danh mục tại điểm nối.
- Ứng dụng chỉ phục vụ mục đích **học tập & nghiên cứu khoa học**, không phải khuyến nghị đầu tư tài chính.

---

<div align="center">

Dữ liệu tham chiếu: [`t162003-lab/BTN5-BollingerBands-HOSE`](https://github.com/t162003-lab/BTN5-BollingerBands-HOSE) • Thực hiện cho dự án **N5_DATA-HOSE**

</div>
