# Emotion-Based Music Player — Sadeleştirilmiş Sistem Tasarımı ve Proje Planı

Bu doküman, ders projesi kapsamını gereksiz karmaşıklıktan arındırarak **temiz, yüksek doğruluklu, görsel olarak etkileyici** ve **tamamen açık kaynak / telifsiz** bileşenlerle çalışan iki fazlı (**Faz 1: Çekirdek MVP $\rightarrow$ Faz 2: İsteğe Bağlı Genişletme**) sistem planını içerir.

> [!IMPORTANT]
> **Temel Tasarım Felsefesi ("Az ama Öz ve Sağlam"):** 7 duygulu karmaşık bir sistemde düşük doğrulukla uğraşmak yerine, Russell'ın **4 Ana Duygu Bölgesi (Happy, Angry, Sad, Relaxed)** ile başlayıp **Görüntü İşleme (DIP) ön işleme adımlarının** ışık ve gürültü altındaki etkisini net biçimde göstermek hem geliştirmeyi çok kolaylaştırır hem de ders değerlendirmesinde en yüksek etkiyi yaratır.

---

## 1. Duygu Modeli: Russell'ın 4 Bölgesi ve Baskın Duygu Seçimi

````carousel
![Projenin Faz 1 için 4 Bölgeli Valence-Arousal Modeli](/C:/Users/aycac/.gemini/antigravity/brain/918264c7-8728-4817-84a5-94b7bd0cf6f6/valence_arousal_4q.jpg)
<!-- slide -->
![Faz 2 Genişletmesi için Russell Circumplex Modeli](/C:/Users/aycac/.gemini/antigravity/brain/918264c7-8728-4817-84a5-94b7bd0cf6f6/russell_circumplex.jpg)
````

### 1.1. Faz 1: 4 Ana Duygu Bölgesi (Başlangıç Hedefi)
Standart yüz veri setlerinde *Disgust* ve *Fear* sınıfları az örnek içerdiği ve birbirine çok karıştığı için ilk aşamada model doğrudan **Russell'ın 4 çeyrek düzlemine** eğitilir:

| Bölge (Quadrant) | Projedeki Sınıf Adı | Valence & Arousal | Veri Setindeki Karşılığı | Müzik Karakteri |
| :---: | :--- | :--- | :--- | :--- |
| **Q1** | **Happy** | Pozitif, Enerjik | `Happy` | Hareketli, neşeli, yüksek tempolu |
| **Q2** | **Angry** | Negatif, Enerjik | `Angry` | Güçlü ritimli, yüksek enerjili / rock-elektronik |
| **Q3** | **Sad** | Negatif, Sakin | `Sad` | Yavaş tempolu, akustik, melankolik |
| **Q4** | **Relaxed** | Pozitif, Sakin | `Neutral` *(Sakin/dingin yüz)* | Lo-fi, ambient, huzurlu enstrümantal |

* **Neden 4 Sınıfla Başlamak Çok Avantajlı?** 7 sınıfta ~%65 olan FER-2013 doğruluğu, bu 4 net sınıfa indirgendiğinde **%80–%88+** seviyesine çıkar; canlı demoda model neredeyse hiç şaşırmaz.
* **Faz 2 (İyi Giderse Genişletme):** 4 sınıf oturduktan sonra ikinci görseldeki çember modeline uygun olarak `Surprise` (*Excited / Delighted*) ve `Fear` (*Alarmed / Stressed*) sınıfları eklenerek 5 veya 6 sınıfa kolayca çıkılabilir.

### 1.2. Birden Fazla Duygu Durumunda "Baskın Duygu" (Dominant Emotion) Mantığı
Sistem iki düzeyde baskınlığı otomatik seçer:
1. **Tek Yüzde Karma İfade:** Sınıflandırıcı her zaman olasılık dağılımı üretir (örneğin `%62 Happy, %23 Relaxed, %10 Sad, %5 Angry`). Sistem en yüksek olasılıklı sınıfı (`argmax` $\rightarrow$ **Happy**) **Baskın Duygu** olarak seçip müziği ona göre başlatır; web panelinde ise tüm yüzdeleri çubuk grafik olarak gösterir.
2. **Aynı Karede Birden Fazla Kişi:** Fotoğrafta veya kamerada birden fazla yüz tespit edilirse, çerçeve alanı (`w × h`) en büyük olan (kameraya en yakın ana kullanıcı) yüz seçilir *(veya arayüzde tüm yüzler kutu içine alınıp ana kullanıcının kutusu yeşil vurgulanır)*.

---

## 2. Sadeleştirilmiş Uçtan Uca Pipeline

```mermaid
flowchart LR
    A["Web Paneli Girişi (Fotoğraf Yükle veya Kamera Karesi)"] --> B["Yüz Tespiti ve Kırpma (OpenCV Haar / YuNet)"]
    B --> C["Görüntü İşleme Hattı (Gri -> Gürültü Filtresi -> CLAHE)"]
    C --> D["4 Sınıflı CNN Modeli (Happy, Angry, Sad, Relaxed)"]
    D --> E["Baskın Duygu Seçimi (Argmax Olasılık)"]
    E --> F["Yerel MP3 Seçimi ve Web Oynatıcı (Faz 2: Spotify Embed)"]
```

### Görüntü İşleme (EEM463) Adımları — Net ve Odaklı
Dersin konusu **Image Processing** olduğu için karmaşık derin öğrenme numaraları yerine şu 4 temel ön işleme adımını hem kodda hem web ekranında adım adım göstereceğiz:
1. **Yüz Lokalizasyonu ve ROI Kırpma:** Arka plan gürültüsünü (*background interference*) tamamen atmak için yüz bölgesinin kesilmesi ve standart boyuta ($48 \times 48$ veya $64 \times 64$) **Bilinear Interpolation** ile ölçeklenmesi.
2. **Gri Seviye Dönüşümü (Grayscale):** Renk sapmalarından bağımsız yoğunluk işleme.
3. **Gürültü Azaltma (Spatial Filtering):** Kenarları koruyan **Bilateral Filter** veya **Median Filter** ($3 \times 3$) ile kamera sensör karıncalanmasının temizlenmesi.
4. **Aydınlatma Düzeltme (Histogram Eşitleme vs. CLAHE):** Karanlık veya yandan ışık alan yüzlerde **Global Histogram Equalization** ile **CLAHE** (*Contrast Limited Adaptive Histogram Equalization*) çıktılarının ve histogram grafiklerinin karşılaştırılması.

---

## 3. Açık Kaynak (Open-Source) ve Telifsiz Veri Seti Stratejisi

İleride GitHub paylaşımında, raporda veya sunumda hiçbir **telif / lisans (copyright)** engeliyle karşılaşmamak için veri kaynaklarını şu şekilde seçmeliyiz:

> [!WARNING]
> **Lisans Notu:** *RAF-DB* ve *AffectNet* resmi olarak üniversite üzerinden akademik izin formu imzalanmasını gerektirir ve açık yeniden dağıtıma kapalıdır. Sorunsuz açık kaynak kullanım için aşağıdaki kombinasyon en güvenli yoldur.

### 3.1. Yüz İfadesi Veri Setleri (Açık Erişim & Güvenli Lisans)
1. **FER-2013 + Microsoft FER+ (`microsoft/FERPlus` — MIT Lisansı) [Ana Veri Seti]:**
   * Kaggle'daki açık **FER-2013** görüntülerini, Microsoft Research'ün **MIT Lisansı** (tamamen özgür açık kaynak) ile yayınladığı yeniden etiketlenmiş temiz **FER+** (`fer2013new.csv`) etiketleriyle birleştirerek kullanacağız. Hem etiket kalitesi çok yükselir hem de açık kaynak lisansı temizdir.
   * *Linkler:* [FER-2013 (Kaggle)](https://www.kaggle.com/datasets/msambare/fer2013) + [Microsoft FERPlus (GitHub - MIT)](https://github.com/microsoft/FERPlus)
2. **İkinci Karşılaştırma Veri Seti — KDEF veya MMAFEDB / CK+ (Açık Akademik Kıyas):**
   * İki veri setiyle deneme hedefiniz için, FER-2013 (düşük çözünürlük, $48 \times 48$) yanında Kaggle üzerindeki açık **MMA Facial Expression** veya **CK+48** veri setiyle çapraz test yapabiliriz. Böylece *"modelimiz farklı veri setinde ve kendi kamera görüntülerimizde de çalışıyor"* diyebilirsiniz.

### 3.2. Müzik Dosyaları (Telifsiz CC0 / Creative Commons)
* **Faz 1 (Basit ve %100 Sorunsuz Başlangıç):** Her duygu klasörüne (`data/music/happy`, `angry`, `sad`, `relaxed`) **Free Music Archive (FMA)**, **MTG-Jamendo** veya **Pixabay / FreePD** üzerinden **CC0 (Kamu Malı) / Creative Commons** lisanslı 4–5'er adet MP3 (toplam 16–20 şarkı) koyacağız. İnternet kesilse bile sunumda anında çalar, telif ihtarı yemez.
* **Akademik Referans Veri Seti:** Raporda 4 bölgeli müzik-duygu eşleştirmesinin literatür dayanağı olarak doğrudan sizin görselinizdeki 4 bölgeyi kullanan **4Q Audio Emotion Dataset (Panda et al., Russell Quadrants)** kaynak gösterilecektir: [Kaggle - 4Q Audio Emotion Dataset](https://www.kaggle.com/datasets/imsparsh/4q-audio-emotion-dataset-russell).
* **Faz 2 (Opsiyonel Spotify Bağlantısı):** Temel sistem bittikten sonra vakit kalırsa, açık Spotify şarkı ID'leri içeren bir CSV listesinden `open.spotify.com/embed/track/<id>` web oynatıcısı tek satır `iframe` ile arayüze eklenebilir.

---

## 4. Web Paneli Tasarımı (Streamlit)

Kurulumu ve kullanımı en kolay modern Python web arayüzü **Streamlit**'tir (HTML/CSS/JS yazmadan doğrudan Python ile tarayıcıda çalışır):

* **Sol Panel (Giriş):** *"Fotoğraf Yükle"* sekmesi ve *"Web Kamerasından Çek"* (`st.camera_input`) sekmesi.
* **Orta Panel (Görüntü İşleme Vitrini — Ders Puanı Kısmı):** Yan yana 3 küçük görsel + histogram:
  1. Ham Yüz Karesi
  2. Gürültü Filtresi + Global HE
  3. Gürültü Filtresi + **CLAHE** *(Modelin girdisi)*
* **Sağ Panel (Sonuç & Müzik Çalar):**
  * 4 duygunun olasılık çubukları ve seçilen **Baskın Duygu** rozeti,
  * Paylaştığınız **4 Bölgeli Valence–Arousal** koordinat düzlemi üzerinde tahmini gösteren nokta,
  * Seçilen duyguya ait şarkıyı çalan yerleşik web ses oynatıcısı (`st.audio`) ve *"Başka Şarkı Öner"* butonu.

---

## 5. Sadeleştirilmiş 5 Adımlı Uygulama Planı ve İş Bölümü

| Adım | Görev Tanımı | Sorumlu | Zorluk |
| :---: | :--- | :---: | :---: |
| **1** | FER-2013 + FER+ verisinin indirilmesi ve **4 sınıfa** (`Happy, Angry, Sad, Neutral->Relaxed`) filtrelenmesi + 16 adet telifsiz MP3 seçimi | Tüm Ekip | Kolay |
| **2** | OpenCV yüz kesme, gri dönüşüm, Median/Bilateral filtre ve HE vs. CLAHE ön işleme modülünün yazılması (`preprocessing.py`) | **Üye 1** | Orta |
| **3** | Hafif bir CNN modelinin 4 sınıf üzerinde eğitilmesi; **Ön İşlemesiz vs. CLAHE'li** doğruluk ve Confusion Matrix kıyası (`train.py`) | **Üye 2** | Orta |
| **4** | Streamlit web panelinin, 4 bölgeli Valence–Arousal grafiğinin ve yerel MP3 çaların birleştirilmesi (`app.py`) | **Üye 3** | Kolay–Orta |
| **5** | *(Vakit Kalırsa Faz 2)* 5./6. duygu (`Surprise`) ekleme denemesi veya Spotify Embed oynatıcı opsiyonu + Rapor & Sunum | Tüm Ekip | Opsiyonel |
