

🩺 OncoAI — Klinik Tümör Hücre Analiz ve Karar Destek Sistemi




OncoAI, Kaggle Breast Cancer Wisconsin (Diagnostic) veri seti kullanılarak sıfırdan geliştirilmiş; meme biyopsisi görüntülerinden elde edilen mikroskobik hücre çekirdeği ölçümlerini analiz ederek tümörün İyi Huylu (Benign) veya Kötü Huylu (Malignant) olma olasılığını gerçek zamanlı hesaplayan uçtan uca bir Makine Öğrenmesi ve Web uygulamasıdır.

🚀 Öne Çıkan Özellikler

• 🔬 Bilimsel Veri Mühendisliği: 569 hastaya ait 30 farklı hücre morfolojisi ölçümü temizlenmiş; veri sızıntısını (Data Leakage) önlemek amacıyla eğitim ve test ayrımı sonrasında yalnızca eğitim verisi üzerinde MinMaxScaler eğitilmiştir.
• 🏆 Yüksek Teşhis Başarısı (%97.62 F1): Dört farklı sınıflandırma algoritması kıyaslanmış ve L2 Regularized Logistic Regression modeli ile %97.62 Test F1 Skoru elde edilmiştir.
• 📊 Özellik Seçimi ve Açıklanabilirlik (Explainable AI): Model katsayıları (coef_) analiz edilerek kanser kararını en çok etkileyen kritik biyolojik parametreler tespit edilmiş ve özellik sayısı azaltıldığında dahi zirve başarının korunduğu doğrulanmıştır.
• 💻 Modern Klinik Web Arayüzü (Flask): Koyu temalı, iki sütunlu profesyonel dashboard arayüzü üzerinden kullanıcıların kritik hücre ölçümlerini girerek veya tek tıkla örnek hasta vakalarını yükleyerek anlık olasılık dağılımı alması sağlanmıştır.

🧠 Model Geliştirme ve Kıyaslama Süreci


Sıra	Algoritma	Test F1 Skoru	Mühendislik Notu
1
	Logistic Regression	%97.62	🏆 Şampiyon Final Model (En yüksek genelleme gücü)
2
	k-Nearest Neighbors (k=5)	%95.35	Mesafe tabanlı güçlü ayrım
3
	LightGBM Classifier	%95.24	Gradyan artırmalı ağaç modeli
4
	Decision Tree (max_depth=4)	%93.02	Aşırı ezberleme (Overfitting) sınırlandırılmış ağaç

🧠 Model Geliştirme ve Kıyaslama SüreciE-Tablolar'a aktar

🔍 Teşhiste En Belirleyici 5 Biyolojik Parametre

Modelin ağırlık katsayıları incelendiğinde kötü huylu tümör ayrımında en yüksek etkiye sahip ilk 5 hücresel ölçüm şunlardır:
1. concave points_worst (En Kötü İçbükey Nokta Sayısı)
2. texture_worst (En Kötü Hücre Doku Yapısı)
3. radius_worst (En Kötü Hücre Çekirdek Yarıçapı)
4. concave points_mean (Ortalama İçbükey Nokta Sayısı)
5. perimeter_worst (En Kötü Çekirdek Çevre Uzunluğu)

📂 Depo Yapısı

OncoAI-Meme-Kanseri-Tespiti/
├── app.py                                   # Flask web sunucusu ve klinik dashboard arayüzü
├── oncoai_model.pkl                         # Eğitilmiş Logistic Regression modeli, scaler ve referans değerler
├── meme_kanseri_tahmini_projemiz.ipynb      # Keşifçi veri analizi, model yarıştırma ve özellik seçimi defteri
├── requirements.txt                         # Bulut dağıtımı için gerekli Python kütüphaneleri
└── README.md                                # Proje dokümantasyonu
Kodu dikkatli kullanın.

⚙️ Yerel Bilgisayarda Çalıştırma

bash
# 1. Depoyu klonlayın
git clone https://github.com/doganonder0634-lab/OncoAI-Breast-Cancer-Detection.git

# 2. Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt

# 3. Uygulamayı başlatın
python app.py
Kodu dikkatli kullanın.
Tarayıcınızda http://127.0.0.1:5000 adresine giderek arayüzü kullanabilirsiniz.

⚠️ Tıbbi ve Yasal Sorumluluk Reddi

Bu proje yalnızca eğitim, akademik araştırma ve portföy geliştirme amacıyla oluşturulmuş bir yapay zeka karar destek prototipidir. Üretilen tahminler kesin tıbbi teşhis yerine geçmez ve klinik kararlarda tek başına kullanılmamalıdır.
Geliştirici: Doğan Önder • Yapay Zeka & Veri Bilimi Portföy Projesi (2026)
