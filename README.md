# Emotion-Based Music Player (EEM463 Görüntü İşleme Projesi)

Yüz ifadelerinden görüntü işleme (**OpenCV: Yüz Lokalizasyonu, Affine Göz Hizalama, Bilateral Filtre, Adaptif Gamma ve CLAHE**) ve **TensorFlow / Keras CNN** kullanarak kullanıcının **Russell 4-Bölge (`Happy`, `Angry`, `Sad`, `Relaxed`)** modelindeki **baskın duygusunu** tespit eden ve buna uygun telifsiz müzik çalan web uygulaması.

---

## 1. Hızlı Kurulum ve Çalıştırma

Python 3.10–3.12 kurulu bir terminalde proje klasörüne girip paketleri yükleyin:

```bash
cd "emotion-music-player"
pip install -r requirements.txt
streamlit run app.py
```

Komutu çalıştırdığınızda tarayıcınızda otomatik olarak web paneli açılır. Henüz model eğitmeden veya MP3 indirmeden bile arayüzü **Demo Modunda** hemen test edebilirsiniz (ilk çalıştırmada `data/music/` klasörlerine otomatik örnek WAV akorları oluşturulur).

---

## 2. Veri Seti ve TensorFlow Model Eğitimi (Üye 3)

### Açık Kaynak Veri Setleri
1. **FER-2013 (Kaggle):** https://www.kaggle.com/datasets/msambare/fer2013
2. **Microsoft FERPlus (MIT Lisansı):** https://github.com/microsoft/FERPlus (`fer2013new.csv`)

### Eğitim Adımları
* Kaggle'dan indirdiğiniz `train/` ve `test/` klasörlerini `data/fer2013/` içine koyun *(veya `fer2013.csv` + `fer2013new.csv` dosyalarını aynı klasöre bırakın)*.
* Google Colab'de veya bilgisayarınızda eğitim betiğini çalıştırın:

```bash
python notebooks/train_ferplus_4q_tf.py
```

* Eğitim tamamlandığında:
  * `models/emotion_cnn_4q.keras` model dosyası kaydedilir ve `app.py` otomatik olarak gerçek CNN modeline geçer.
  * `models/confusion_matrix_4q.png` ve **Karanlık Ortamda Ön İşlemesiz vs. CLAHE'li Ablasyon Sonucu** ekrana yazdırılır.

---

## 3. Faz 1 Telifsiz Müzik Dosyalarını Ekleme (Üye 4)

[FreePD (CC0)](https://freepd.com/) veya [Pixabay Music](https://pixabay.com/music/) üzerinden indirdiğiniz `.mp3` veya `.wav` şarkıları ilgili duygu klasörlerine atmanız yeterlidir:

* `data/music/happy/` — Neşeli, enerjik şarkılar
* `data/music/angry/` — Güçlü ritimli, yüksek enerjili şarkılar
* `data/music/sad/` — Sakin, akustik, melankolik şarkılar
* `data/music/relaxed/` — Huzurlu, lo-fi, ambient şarkılar

---

## 4. 4 Kişilik Ekip Modül Dağılımı

* **Üye 1 (`src/face_detector.py`):** OpenCV yüz lokalizasyonu, birden fazla yüzde ana kullanıcı seçimi, Affine göz hizalama ve Bilinear interpolasyon.
* **Üye 2 (`src/preprocessing.py`):** Gri seviye dönüşümü, Median/Gaussian/Bilateral gürültü azaltma, Adaptif Gamma, Global Histogram Eşitleme vs. CLAHE ve bozulma simülatörü.
* **Üye 3 (`src/model_tf.py`, `notebooks/train_ferplus_4q_tf.py`):** FER-2013 / FERPlus 4-sınıf veri hattı, TensorFlow/Keras CNN eğitimi, Confusion Matrix ve CLAHE ablasyon deneyi.
* **Üye 4 (`src/music_player.py`, `app.py`):** Baskın duygu ve Russell Valence–Arousal 4-bölge grafiği, yerel müzik yönetimi ve Streamlit web paneli.
