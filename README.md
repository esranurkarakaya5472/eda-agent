# EDA Agent

CSV dosyalarını tek akışta inceleyen veri analizi asistanı. Veriyi profiller, kural tabanlı kararlarla temizler, etkileşimli bir panel hazırlar ve Gemini ile Türkçe yönetici özeti yazar.

> Projenin temelini eğitmenim attı, ben genişlettim.

## Nasıl çalışır

```
CSV → Yükleme → Profil → Karar planı → Rapor → Temizleme → Panel
                   │
                   └→ Gemini özeti ve sohbet (isteğe bağlı)
```

- **Hesabı Pandas yapar, yorumu model yazar.** Gemini'ye ham satırlar değil, hesaplanan profil gönderilir.
- **Anahtar zorunlu değildir.** `GEMINI_API_KEY` yoksa akış, yapay zeka özeti olmadan tamamlanır.

### Temizleme kuralları

| Durum | İşlem |
|---|---|
| Sayısal eksik, dağılım çarpık (\|skew\| ≥ 2) | Medyan ile doldurma |
| Sayısal eksik, dağılım dengeli | Ortalama ile doldurma |
| Kategorik eksik | `Bilinmiyor` etiketi |
| Aykırı değer | IQR sınırına çekme (hedef sütun hariç) |
| Neredeyse sabit sütun | Sütunu çıkarma |

## Kurulum

Python 3.10 veya üzeri gerekir.

```bash
git clone https://github.com/esranurkarakaya5472/eda-agent.git
cd eda-agent
pip install -r requirements.txt
cp .env.example .env   # isteğe bağlı: GEMINI_API_KEY değerini girin
```

## Kullanım

```bash
streamlit run app.py                         # web arayüzü
python main.py data/sample_customers.csv     # tek dosya
python main.py --watch                       # incoming/ klasörünü izler
```

Raporlar `reports/`, temizlenmiş veri `processed/` klasörüne yazılır.

## Testler

```bash
python -m pytest
```

Birim testleri yükleyiciyi, profil çıkarıcıyı ve temizleyiciyi; entegrasyon testleri bu adımların birlikte çalışmasını kapsar.

## Proje yapısı

```
├── app.py              # Streamlit arayüzü
├── main.py             # Komut satırı ve klasör izleme
├── agent.py            # Akış ve karar planı
├── generate_sample.py  # Örnek veri üretimi
├── tools/              # loader, profiler, cleaner, llm, reporter, dashboard
├── tests/              # Birim ve entegrasyon testleri
└── data/               # Örnek veri setleri
```

## Teknolojiler

Python · Pandas · NumPy · Plotly · Streamlit · Google Gemini · Pytest
