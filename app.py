from flask import Flask, render_template_string, request
import pandas as pd
import os 
import joblib
paket = joblib.load("oncoai_model.pkl")
lr_classifer = paket["model"]
scaler = paket["scaler"]
ortalama_hasta = paket["ortalama"]
app = Flask(__name__)

html_tasarim = """
<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <title>OncoAI | Klinik Tümör Hücre Analiz Sistemi</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, sans-serif; }
        body { background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%); color: #f8fafc; min-height: 100vh; display: flex; justify-content: center; align-items: center; padding: 30px 15px; }
        .dashboard { background: rgba(30, 41, 59, 0.9); border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 20px; box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.6); width: 100%; max-width: 880px; overflow: hidden; }
        .header { background: linear-gradient(90deg, #0284c7, #2563eb); padding: 24px 32px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
        .header h1 { font-size: 22px; font-weight: 700; }
        .header p { font-size: 13px; color: #e0f2fe; margin-top: 4px; }
        .badge { background: rgba(15, 23, 42, 0.45); border: 1px solid rgba(255, 255, 255, 0.25); padding: 8px 14px; border-radius: 999px; font-size: 12px; font-weight: 600; }
        .content { display: grid; grid-template-columns: 1.3fr 1fr; gap: 28px; padding: 30px 32px; }
        .preset-bar { display: flex; gap: 10px; margin-bottom: 18px; }
        .preset-btn { flex: 1; padding: 9px 10px; border-radius: 8px; border: 1px solid rgba(148, 163, 184, 0.3); background: rgba(15, 23, 42, 0.6); color: #cbd5e1; font-size: 12px; font-weight: 600; cursor: pointer; }
        .preset-btn:hover { background: rgba(56, 189, 248, 0.15); border-color: #38bdf8; color: #fff; }
        .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
        .full-col { grid-column: span 2; }
        label { display: block; font-size: 12px; color: #94a3b8; font-weight: 600; margin-bottom: 6px; }
        label span { color: #38bdf8; font-weight: 400; }
        input { width: 100%; padding: 10px 12px; background: #0f172a; border: 1px solid #334155; border-radius: 10px; color: #f8fafc; font-size: 14px; }
        input:focus { outline: none; border-color: #38bdf8; }
        .submit-btn { width: 100%; margin-top: 20px; padding: 14px; border: none; border-radius: 12px; background: linear-gradient(90deg, #0ea5e9, #3b82f6); color: white; font-size: 15px; font-weight: 700; cursor: pointer; }
        .result-panel { background: rgba(15, 23, 42, 0.75); border: 1px solid #334155; border-radius: 16px; padding: 24px; display: flex; flex-direction: column; justify-content: space-between; }
        .result-title { font-size: 13px; text-transform: uppercase; letter-spacing: 1px; color: #94a3b8; margin-bottom: 14px; }
        .status-card { padding: 18px; border-radius: 12px; text-align: center; margin-bottom: 18px; }
        .status-risk { background: rgba(239, 68, 68, 0.15); border: 1px solid rgba(239, 68, 68, 0.5); color: #fca5a5; }
        .status-safe { background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(16, 185, 129, 0.5); color: #6ee7b7; }
        .status-idle { background: rgba(148, 163, 184, 0.1); border: 1px dashed #475569; color: #94a3b8; }
        .status-card h2 { font-size: 19px; margin-bottom: 6px; }
        .status-card p { font-size: 13px; }
        .bar-label { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 5px; color: #cbd5e1; }
        .bar-bg { width: 100%; height: 10px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-bottom: 12px; }
        .bar-fill-risk { height: 100%; background: linear-gradient(90deg, #f97316, #ef4444); }
        .bar-fill-safe { height: 100%; background: linear-gradient(90deg, #10b981, #06b6d4); }
        .meta-box { border-top: 1px solid #334155; padding-top: 14px; font-size: 11.5px; color: #64748b; line-height: 1.5; }
    </style>
    <script>
        function ornekDoldur(tip) {
            if (tip === 'risk') {
                document.getElementById('cp_worst').value = '0.240';
                document.getElementById('tex_worst').value = '32.0';
                document.getElementById('rad_worst').value = '24.5';
                document.getElementById('cp_mean').value = '0.130';
                document.getElementById('per_worst').value = '165.0';
            } else {
                document.getElementById('cp_worst').value = '0.040';
                document.getElementById('tex_worst').value = '18.0';
                document.getElementById('rad_worst').value = '11.5';
                document.getElementById('cp_mean').value = '0.020';
                document.getElementById('per_worst').value = '74.0';
            }
        }
    </script>
</head>
<body>
    <div class="dashboard">
        <div class="header">
            <div>
                <h1>🩺 OncoAI — Tümör Hücre Analiz Paneli</h1>
                <p>Breast Cancer Wisconsin Veri Seti • Biyopsi Çekirdek Morfolojisi Tahmini</p>
            </div>
            <div class="badge">🏆 Şampiyon: Logistic Regression (F1: %97.62)</div>
        </div>
        <div class="content">
            <div>
                <div class="preset-bar">
                    <button type="button" class="preset-btn" onclick="ornekDoldur('safe')">✅ Örnek İyi Huylu Vaka</button>
                    <button type="button" class="preset-btn" onclick="ornekDoldur('risk')">⚠️ Örnek Kötü Huylu Vaka</button>
                </div>
                <form method="POST">
                    <div class="form-grid">
                        <div>
                            <label>En Kötü İçbükey Nokta <span>(concave points_worst)</span></label>
                            <input type="number" step="0.001" id="cp_worst" name="cp_worst" value="{{ degerler.cp_worst }}" required>
                        </div>
                        <div>
                            <label>Ortalama İçbükey Nokta <span>(concave points_mean)</span></label>
                            <input type="number" step="0.001" id="cp_mean" name="cp_mean" value="{{ degerler.cp_mean }}" required>
                        </div>
                        <div>
                            <label>En Kötü Doku Yapısı <span>(texture_worst)</span></label>
                            <input type="number" step="0.1" id="tex_worst" name="tex_worst" value="{{ degerler.tex_worst }}" required>
                        </div>
                        <div>
                            <label>En Kötü Hücre Yarıçapı <span>(radius_worst)</span></label>
                            <input type="number" step="0.1" id="rad_worst" name="rad_worst" value="{{ degerler.rad_worst }}" required>
                        </div>
                        <div class="full-col">
                            <label>En Kötü Çevre Uzunluğu <span>(perimeter_worst)</span></label>
                            <input type="number" step="0.1" id="per_worst" name="per_worst" value="{{ degerler.per_worst }}" required>
                        </div>
                    </div>
                    <button type="submit" class="submit-btn">🔬 Klinik Yapay Zeka Analizini Başlat</button>
                </form>
            </div>
            <div class="result-panel">
                <div>
                    <div class="result-title">📊 Model Teşhis Çıktısı</div>
                    {% if tahmin is not none %}
                        {% if tahmin == 1 %}
                        <div class="status-card status-risk">
                            <h2>⚠️ KÖTÜ HUYLU (Malignant)</h2>
                            <p>Yüksek hücresel düzensizlik profili tespit edildi.</p>
                        </div>
                        {% else %}
                        <div class="status-card status-safe">
                            <h2>✅ İYİ HUYLU (Benign)</h2>
                            <p>Hücre ölçümleri normal morfolojik sınırlarda.</p>
                        </div>
                        {% endif %}
                        <div class="bar-label"><span>Kötü Huylu (Malignant) Olasılığı</span><strong>%{{ risk_yuzde }}</strong></div>
                        <div class="bar-bg"><div class="bar-fill-risk" style="width: {{ risk_yuzde }}%;"></div></div>
                        <div class="bar-label"><span>İyi Huylu (Benign) Olasılığı</span><strong>%{{ guvenli_yuzde }}</strong></div>
                        <div class="bar-bg"><div class="bar-fill-safe" style="width: {{ guvenli_yuzde }}%;"></div></div>
                    {% else %}
                        <div class="status-card status-idle">
                            <h2>Analiz Bekleniyor</h2>
                            <p>Sol panelden ölçüm değerlerini girin veya üstteki örnek vaka butonlarını kullanarak modeli test edin.</p>
                        </div>
                    {% endif %}
                </div>
                <div class="meta-box">
                    <strong>Model Mimarisi:</strong> MinMaxScaler + L2 Logistic Regression (569 Vaka, 30 Özellik).<br>
                    *Not: Bu sistem eğitim ve portföy amaçlı bir prototiptir; kesin tıbbi tanı yerine geçmez.
                </div>
            </div>
        </div>
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def ana_sayfa():
    tahmin = None
    risk_yuzde = 0
    guvenli_yuzde = 0
    degerler = {"cp_worst": "0.110", "tex_worst": "25.0", "rad_worst": "16.0", "cp_mean": "0.050", "per_worst": "105.0"}

    if request.method == "POST":
        degerler = request.form.to_dict()
        hasta_df = pd.DataFrame([ortalama_hasta])
        hasta_df["concave points_worst"] = float(degerler["cp_worst"])
        hasta_df["texture_worst"] = float(degerler["tex_worst"])
        hasta_df["radius_worst"] = float(degerler["rad_worst"])
        hasta_df["concave points_mean"] = float(degerler["cp_mean"])
        hasta_df["perimeter_worst"] = float(degerler["per_worst"])

        hasta_skaler = scaler.transform(hasta_df)
        tahmin = int(lr_classifer.predict(hasta_skaler)[0])
        olas = lr_classifer.predict_proba(hasta_skaler)[0]
        guvenli_yuzde = round(olas[0] * 100, 2)
        risk_yuzde = round(olas[1] * 100, 2)

    return render_template_string(html_tasarim, tahmin=tahmin, risk_yuzde=risk_yuzde, guvenli_yuzde=guvenli_yuzde, degerler=degerler)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
